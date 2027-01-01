//! Index-based Wengert DAG tape (`Graph<T>`) for arbitrary differentiable DSP
//! topologies (skip connections, parallel crossovers, shared wet/dry paths).
//!
//! Stores intermediate forward activations in a flat arena indexed by
//! [`NodeId`], propagates gradients in reverse topological order with
//! multi-consumer accumulation, and automatically skips `backward()` on
//! parameterless ancestor subgraphs (such as an `Fft` front-end) when the
//! caller only needs parameter gradients.

use ndarray::{ArrayD, IxDyn};

use crate::error::AutodiffError;
use crate::module::{DiffModule, Scalar, copy_tensor_into, ensure_buffer};
use crate::tensor::DiffTensor;

/// Handle to a node in a [`Graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

enum NodeKind<T: Scalar> {
    /// External graph input.
    Input,
    /// Single-input differentiable module applied to `src`.
    Module {
        src: NodeId,
        module: Box<dyn DiffModule<T>>,
    },
    /// Element-wise sum of two nodes (e.g., dry/wet skip connection or crossover sum).
    Add(NodeId, NodeId),
}

/// Arena-backed differentiable DSP DAG.
pub struct Graph<T: Scalar = f64> {
    nodes: Vec<NodeKind<T>>,
    /// Reusable forward activation slots indexed by `NodeId`.
    activations: Vec<DiffTensor<T>>,
    /// Whether each activation slot was populated by the latest forward pass.
    activation_valid: Vec<bool>,
    /// Reusable reverse-mode cotangent slots indexed by `NodeId`.
    grads: Vec<DiffTensor<T>>,
    /// Whether each cotangent slot was populated by the latest backward pass.
    grad_valid: Vec<bool>,
    /// Reusable scratch buffer for multi-consumer gradient accumulation.
    scratch_grad: DiffTensor<T>,
    /// Whether each node has at least one trainable ancestor (including itself).
    needs_grad: Vec<bool>,
}

impl<T: Scalar> Default for Graph<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Scalar> Graph<T> {
    /// Create an empty computation graph.
    #[must_use]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            activations: Vec::new(),
            activation_valid: Vec::new(),
            grads: Vec::new(),
            grad_valid: Vec::new(),
            scratch_grad: DiffTensor::zeros(IxDyn(&[])),
            needs_grad: Vec::new(),
        }
    }

    /// Register an external graph input node.
    pub fn add_input(&mut self) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(NodeKind::Input);
        self.activations.push(DiffTensor::zeros(IxDyn(&[])));
        self.activation_valid.push(false);
        self.grads.push(DiffTensor::zeros(IxDyn(&[])));
        self.grad_valid.push(false);
        self.needs_grad.push(false);
        id
    }

    /// Apply a [`DiffModule`] to an existing node `src`.
    pub fn add_module(&mut self, src: NodeId, module: Box<dyn DiffModule<T>>) -> NodeId {
        let id = NodeId(self.nodes.len());
        let src_trainable = self.needs_grad.get(src.0).copied().unwrap_or(false);
        let trainable = module.has_parameters() || src_trainable;
        self.nodes.push(NodeKind::Module { src, module });
        self.activations.push(DiffTensor::zeros(IxDyn(&[])));
        self.activation_valid.push(false);
        self.grads.push(DiffTensor::zeros(IxDyn(&[])));
        self.grad_valid.push(false);
        self.needs_grad.push(trainable);
        id
    }

    /// Add two nodes element-wise (dry/wet skip connection or parallel branch sum).
    pub fn add_sum(&mut self, lhs: NodeId, rhs: NodeId) -> NodeId {
        let id = NodeId(self.nodes.len());
        let trainable = self.needs_grad.get(lhs.0).copied().unwrap_or(false)
            || self.needs_grad.get(rhs.0).copied().unwrap_or(false);
        self.nodes.push(NodeKind::Add(lhs, rhs));
        self.activations.push(DiffTensor::zeros(IxDyn(&[])));
        self.activation_valid.push(false);
        self.grads.push(DiffTensor::zeros(IxDyn(&[])));
        self.grad_valid.push(false);
        self.needs_grad.push(trainable);
        id
    }

    /// Return a reference to the cached forward activation of `id` from the most
    /// recent `forward` / `forward_into` call, if valid.
    #[must_use]
    pub fn node_activation(&self, id: NodeId) -> Option<&DiffTensor<T>> {
        if self.activation_valid.get(id.0).copied().unwrap_or(false) {
            self.activations.get(id.0)
        } else {
            None
        }
    }

    /// Return a reference to the cached reverse-mode gradient of `id` from the
    /// most recent `backward` / `backward_into` call, if valid.
    #[must_use]
    pub fn node_grad(&self, id: NodeId) -> Option<&DiffTensor<T>> {
        if self.grad_valid.get(id.0).copied().unwrap_or(false) {
            self.grads.get(id.0)
        } else {
            None
        }
    }

    fn eval_nodes_up_to(&mut self, output_id: NodeId) -> Result<(), AutodiffError> {
        if output_id.0 >= self.nodes.len() {
            return Err(AutodiffError::Message(format!(
                "Graph::forward: output node {} out of bounds (len {})",
                output_id.0,
                self.nodes.len()
            )));
        }
        for (idx, node) in self.nodes.iter().take(output_id.0 + 1).enumerate() {
            match node {
                NodeKind::Input => {
                    if !self.activation_valid.get(idx).copied().unwrap_or(false) {
                        return Err(AutodiffError::Message(format!(
                            "Graph::forward: missing value for input node {idx}"
                        )));
                    }
                }
                NodeKind::Module { src, module } => {
                    if src.0 >= idx || !self.activation_valid.get(src.0).copied().unwrap_or(false) {
                        return Err(AutodiffError::Message(format!(
                            "Graph::forward: source node {} not evaluated",
                            src.0
                        )));
                    }
                    let (left, right) =
                        self.activations.split_at_mut_checked(idx).ok_or_else(|| {
                            AutodiffError::Message(
                                "Graph::forward: activation arena mismatch".to_string(),
                            )
                        })?;
                    let src_val = left.get(src.0).ok_or_else(|| {
                        AutodiffError::Message(format!(
                            "Graph::forward: source node {} out of bounds",
                            src.0
                        ))
                    })?;
                    let dst_val = right.first_mut().ok_or_else(|| {
                        AutodiffError::Message(
                            "Graph::forward: missing activation slot".to_string(),
                        )
                    })?;
                    module.forward_into(src_val, dst_val)?;
                    if let Some(flag) = self.activation_valid.get_mut(idx) {
                        *flag = true;
                    }
                }
                NodeKind::Add(lhs, rhs) => {
                    if lhs.0 >= idx || !self.activation_valid.get(lhs.0).copied().unwrap_or(false) {
                        return Err(AutodiffError::Message(format!(
                            "Graph::forward: lhs node {} not evaluated",
                            lhs.0
                        )));
                    }
                    if rhs.0 >= idx || !self.activation_valid.get(rhs.0).copied().unwrap_or(false) {
                        return Err(AutodiffError::Message(format!(
                            "Graph::forward: rhs node {} not evaluated",
                            rhs.0
                        )));
                    }
                    let (left, right) =
                        self.activations.split_at_mut_checked(idx).ok_or_else(|| {
                            AutodiffError::Message(
                                "Graph::forward: activation arena mismatch".to_string(),
                            )
                        })?;
                    let a = left.get(lhs.0).ok_or_else(|| {
                        AutodiffError::Message(format!(
                            "Graph::forward: lhs node {} out of bounds",
                            lhs.0
                        ))
                    })?;
                    let b = left.get(rhs.0).ok_or_else(|| {
                        AutodiffError::Message(format!(
                            "Graph::forward: rhs node {} out of bounds",
                            rhs.0
                        ))
                    })?;
                    let dst_val = right.first_mut().ok_or_else(|| {
                        AutodiffError::Message(
                            "Graph::forward: missing activation slot".to_string(),
                        )
                    })?;
                    add_tensors_into(a, b, dst_val)?;
                    if let Some(flag) = self.activation_valid.get_mut(idx) {
                        *flag = true;
                    }
                }
            }
        }
        Ok(())
    }

    /// Zero-allocation steady-state forward pass writing the output at
    /// `output_id` into `out` while reusing the internal activation arena.
    ///
    /// # Errors
    ///
    /// Returns an error if an input is missing or any module forward fails.
    pub fn forward_into(
        &mut self,
        inputs: &[(NodeId, &DiffTensor<T>)],
        output_id: NodeId,
        out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        self.activation_valid.fill(false);
        for &(id, tensor) in inputs {
            let slot = self.activations.get_mut(id.0).ok_or_else(|| {
                AutodiffError::Message(format!(
                    "Graph::forward_into: input node {} out of bounds",
                    id.0
                ))
            })?;
            copy_tensor_into(tensor, slot);
            if let Some(flag) = self.activation_valid.get_mut(id.0) {
                *flag = true;
            }
        }
        self.eval_nodes_up_to(output_id)?;
        if let Some(src_out) = self.activations.get(output_id.0) {
            copy_tensor_into(src_out, out);
        }
        Ok(())
    }

    /// Forward-evaluate the graph in topological order given the input node
    /// values `(input_id, tensor)` and return the output tensor at `output_id`.
    ///
    /// # Errors
    ///
    /// Returns an error if an input is missing or any module forward fails.
    pub fn forward(
        &mut self,
        inputs: &[(NodeId, DiffTensor<T>)],
        output_id: NodeId,
    ) -> Result<DiffTensor<T>, AutodiffError> {
        self.activation_valid.fill(false);
        for (id, tensor) in inputs {
            let slot = self.activations.get_mut(id.0).ok_or_else(|| {
                AutodiffError::Message(format!("Graph::forward: input node {} out of bounds", id.0))
            })?;
            copy_tensor_into(tensor, slot);
            if let Some(flag) = self.activation_valid.get_mut(id.0) {
                *flag = true;
            }
        }
        self.eval_nodes_up_to(output_id)?;
        self.activations.get(output_id.0).cloned().ok_or_else(|| {
            AutodiffError::Message(format!(
                "Graph::forward: output node {} missing",
                output_id.0
            ))
        })
    }

    /// Zero-allocation steady-state reverse-mode backward pass from `output_id`
    /// with upstream gradient `grad_output`.
    ///
    /// Populates all module parameter gradients and stores node cotangents in
    /// the reusable internal arena (accessible via [`node_grad`](Self::node_grad)).
    /// When `skip_non_trainable` is `true`, skips `backward` on parameterless
    /// ancestor subgraphs and uses `backward_params_only` whenever a module's
    /// source node has no trainable ancestors.
    ///
    /// # Errors
    ///
    /// Returns an error if `forward` has not been run or any module backward fails.
    #[allow(clippy::too_many_lines)]
    pub fn backward_into(
        &mut self,
        output_id: NodeId,
        grad_output: &DiffTensor<T>,
        skip_non_trainable: bool,
    ) -> Result<(), AutodiffError> {
        if output_id.0 >= self.nodes.len() {
            return Err(AutodiffError::Message(format!(
                "Graph::backward_into: output node {} out of bounds",
                output_id.0
            )));
        }
        let n = output_id.0 + 1;
        for valid in self.grad_valid.iter_mut().take(n) {
            *valid = false;
        }
        if let Some(slot) = self.grads.get_mut(output_id.0) {
            copy_tensor_into(grad_output, slot);
        }
        if let Some(flag) = self.grad_valid.get_mut(output_id.0) {
            *flag = true;
        }

        for (idx, node) in self.nodes.iter_mut().take(n).enumerate().rev() {
            if !self.grad_valid.get(idx).copied().unwrap_or(false) {
                continue;
            }
            if skip_non_trainable && !self.needs_grad.get(idx).copied().unwrap_or(false) {
                continue;
            }
            match node {
                NodeKind::Input => {}
                NodeKind::Module { src, module } => {
                    let src_idx = src.0;
                    if !self.activation_valid.get(src_idx).copied().unwrap_or(false) {
                        return Err(AutodiffError::Message(format!(
                            "Graph::backward: missing forward activation for node {src_idx}"
                        )));
                    }
                    if !self.activation_valid.get(idx).copied().unwrap_or(false) {
                        return Err(AutodiffError::Message(format!(
                            "Graph::backward: missing forward activation for node {idx}"
                        )));
                    }
                    let (Some(x), Some(y)) =
                        (self.activations.get(src_idx), self.activations.get(idx))
                    else {
                        return Err(AutodiffError::Message(format!(
                            "Graph::backward: missing activation slot for edge {src_idx}->{idx}"
                        )));
                    };
                    let (left_g, right_g) =
                        self.grads.split_at_mut_checked(idx).ok_or_else(|| {
                            AutodiffError::Message(
                                "Graph::backward: gradient arena mismatch".to_string(),
                            )
                        })?;
                    let g_out = right_g.first().ok_or_else(|| {
                        AutodiffError::Message(
                            "Graph::backward: missing output grad slot".to_string(),
                        )
                    })?;
                    let src_needs_grad = self.needs_grad.get(src_idx).copied().unwrap_or(false);
                    if skip_non_trainable && !src_needs_grad {
                        module.backward_params_only(x, y, g_out)?;
                    } else if let Some(dst_slot) = left_g.get_mut(src_idx) {
                        if self.grad_valid.get(src_idx).copied().unwrap_or(false) {
                            module.backward_into(x, y, g_out, &mut self.scratch_grad)?;
                            add_assign_tensor(dst_slot, &self.scratch_grad)?;
                        } else {
                            module.backward_into(x, y, g_out, dst_slot)?;
                            if let Some(flag) = self.grad_valid.get_mut(src_idx) {
                                *flag = true;
                            }
                        }
                    }
                }
                NodeKind::Add(lhs, rhs) => {
                    let lhs_idx = lhs.0;
                    let rhs_idx = rhs.0;
                    let (left_g, right_g) =
                        self.grads.split_at_mut_checked(idx).ok_or_else(|| {
                            AutodiffError::Message(
                                "Graph::backward: gradient arena mismatch".to_string(),
                            )
                        })?;
                    let g_out = right_g.first().ok_or_else(|| {
                        AutodiffError::Message(
                            "Graph::backward: missing output grad slot".to_string(),
                        )
                    })?;
                    if let Some(lhs_slot) = left_g.get_mut(lhs_idx) {
                        if self.grad_valid.get(lhs_idx).copied().unwrap_or(false) {
                            add_assign_tensor(lhs_slot, g_out)?;
                        } else {
                            copy_tensor_into(g_out, lhs_slot);
                            if let Some(flag) = self.grad_valid.get_mut(lhs_idx) {
                                *flag = true;
                            }
                        }
                    }
                    if let Some(rhs_slot) = left_g.get_mut(rhs_idx) {
                        if self.grad_valid.get(rhs_idx).copied().unwrap_or(false) {
                            add_assign_tensor(rhs_slot, g_out)?;
                        } else {
                            copy_tensor_into(g_out, rhs_slot);
                            if let Some(flag) = self.grad_valid.get_mut(rhs_idx) {
                                *flag = true;
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Zero-allocation reverse-mode backward pass computing only parameter
    /// gradients (equivalent to `backward_into(output_id, grad_output, true)`).
    ///
    /// # Errors
    ///
    /// Returns an error if `forward` has not been run or any module backward fails.
    pub fn backward_params_only(
        &mut self,
        output_id: NodeId,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        self.backward_into(output_id, grad_output, true)
    }

    /// Reverse-mode backward pass from `output_id` with upstream gradient
    /// `grad_output`.
    ///
    /// When `skip_non_trainable` is `true`, skips `backward()` on modules that
    /// have no trainable parameters and no trainable ancestors (such as an `Fft`
    /// front-end).
    ///
    /// # Errors
    ///
    /// Returns an error if `forward` has not been run or any module backward fails.
    pub fn backward(
        &mut self,
        output_id: NodeId,
        grad_output: &DiffTensor<T>,
        skip_non_trainable: bool,
    ) -> Result<Vec<Option<DiffTensor<T>>>, AutodiffError> {
        self.backward_into(output_id, grad_output, skip_non_trainable)?;
        let n = output_id.0 + 1;
        let mut out = Vec::with_capacity(n);
        for (valid, grad) in self.grad_valid.iter().zip(&self.grads).take(n) {
            if *valid {
                out.push(Some(grad.clone()));
            } else {
                out.push(None);
            }
        }
        Ok(out)
    }

    /// Zero gradients across all modules in the graph.
    pub fn zero_grad(&mut self) {
        for node in &mut self.nodes {
            if let NodeKind::Module { module, .. } = node {
                module.zero_grad();
            }
        }
    }

    /// Collect references to all parameter tensors across the graph.
    #[must_use]
    pub fn parameters(&self) -> Vec<&ArrayD<T>> {
        let mut out = Vec::new();
        for node in &self.nodes {
            if let NodeKind::Module { module, .. } = node {
                out.extend(module.parameters());
            }
        }
        out
    }

    /// Collect mutable references to all parameter tensors across the graph.
    #[must_use]
    pub fn parameters_mut(&mut self) -> Vec<&mut ArrayD<T>> {
        let mut out = Vec::new();
        for node in &mut self.nodes {
            if let NodeKind::Module { module, .. } = node {
                out.extend(module.parameters_mut());
            }
        }
        out
    }

    /// Collect references to all gradient tensors across the graph.
    #[must_use]
    pub fn gradients(&self) -> Vec<&ArrayD<T>> {
        let mut out = Vec::new();
        for node in &self.nodes {
            if let NodeKind::Module { module, .. } = node {
                out.extend(module.gradients());
            }
        }
        out
    }
}

fn add_tensors_into<T: Scalar>(
    a: &DiffTensor<T>,
    b: &DiffTensor<T>,
    out: &mut DiffTensor<T>,
) -> Result<(), AutodiffError> {
    if a.data.shape() != b.data.shape() {
        return Err(AutodiffError::Message(format!(
            "Graph: tensor shape mismatch in Add: {:?} vs {:?}",
            a.data.shape(),
            b.data.shape()
        )));
    }
    ensure_buffer(out, a.data.shape());
    if let (Some(sa), Some(sb), Some(so)) = (
        a.data.as_slice(),
        b.data.as_slice(),
        out.data.as_slice_mut(),
    ) {
        for ((dst, &va), &vb) in so.iter_mut().zip(sa.iter()).zip(sb.iter()) {
            *dst = va + vb;
        }
    } else {
        ndarray::Zip::from(&mut out.data)
            .and(&a.data)
            .and(&b.data)
            .for_each(|o, &va, &vb| *o = va + vb);
    }
    Ok(())
}

fn add_assign_tensor<T: Scalar>(
    dst: &mut DiffTensor<T>,
    addend: &DiffTensor<T>,
) -> Result<(), AutodiffError> {
    if dst.data.shape() != addend.data.shape() {
        return Err(AutodiffError::Message(format!(
            "Graph: gradient shape mismatch in accumulation: {:?} vs {:?}",
            dst.data.shape(),
            addend.data.shape()
        )));
    }
    if let (Some(sd), Some(sa)) = (dst.data.as_slice_mut(), addend.data.as_slice()) {
        for (d, &a) in sd.iter_mut().zip(sa.iter()) {
            *d += a;
        }
    } else {
        dst.data += &addend.data;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use ndarray::{ArrayD, IxDyn};
    use num_complex::Complex;

    use super::Graph;
    use crate::gain::Gain;
    use crate::tensor::DiffTensor;

    #[test]
    fn dag_skip_connection_forward_and_backward_match_manual() {
        // y = x + Gain(g1)(x) + Gain(g2)(Gain(g1)(x))  (multi-consumer DAG!)
        let mut graph = Graph::<f64>::new();
        let inp = graph.add_input();

        let mut g1 = Gain::<f64>::new(8, 1, 1).expect("gain");
        g1.param[[0, 0]] = 2.0;
        let n1 = graph.add_module(inp, Box::new(g1));

        let mut g2 = Gain::<f64>::new(8, 1, 1).expect("gain");
        g2.param[[0, 0]] = 3.0;
        let n2 = graph.add_module(n1, Box::new(g2));

        let sum1 = graph.add_sum(inp, n1);
        let out = graph.add_sum(sum1, n2);

        let x = DiffTensor::from_array(ArrayD::from_elem(
            IxDyn(&[1, 5, 1]),
            Complex::new(1.0_f64, 0.0),
        ));
        let y = graph.forward(&[(inp, x)], out).expect("forward");
        // y = (1 + 2 + 2*3) * x = 9 * x
        for val in &y.data {
            assert!((val.re - 9.0).abs() < 1e-12);
        }

        let grad_out = DiffTensor::from_array(ArrayD::from_elem(
            IxDyn(&[1, 5, 1]),
            Complex::new(1.0_f64, 0.0),
        ));
        graph.zero_grad();
        let grads = graph.backward(out, &grad_out, false).expect("backward");
        // dy/dx = 9
        let g_inp = grads[inp.0].as_ref().expect("input grad");
        for val in &g_inp.data {
            assert!((val.re - 9.0).abs() < 1e-12);
        }
        // dL/dg1 = 5 bins * (1 + g2) = 5 * 4 = 20; dL/dg2 = 5 bins * g1 = 10.
        let p_grads = graph.gradients();
        assert!((p_grads[0][[0, 0]] - 20.0).abs() < 1e-12);
        assert!((p_grads[1][[0, 0]] - 10.0).abs() < 1e-12);
    }
}
