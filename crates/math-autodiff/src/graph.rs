//! Index-based Wengert DAG tape (`Graph<T>`) for arbitrary differentiable DSP
//! topologies (skip connections, parallel crossovers, shared wet/dry paths).
//!
//! Stores intermediate forward activations in a flat arena indexed by
//! [`NodeId`], propagates gradients in reverse topological order with
//! multi-consumer accumulation, and automatically skips `backward()` on
//! parameterless ancestor subgraphs (such as an `Fft` front-end) when the
//! caller only needs parameter gradients.

use ndarray::ArrayD;
use num_complex::Complex;

use crate::error::AutodiffError;
use crate::module::{DiffModule, Scalar};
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
    /// Cached forward activations indexed by `NodeId`.
    activations: Vec<Option<DiffTensor<T>>>,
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
            needs_grad: Vec::new(),
        }
    }

    /// Register an external graph input node.
    pub fn add_input(&mut self) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(NodeKind::Input);
        self.activations.push(None);
        self.needs_grad.push(false);
        id
    }

    /// Apply a [`DiffModule`] to an existing node `src`.
    pub fn add_module(&mut self, src: NodeId, module: Box<dyn DiffModule<T>>) -> NodeId {
        let id = NodeId(self.nodes.len());
        let trainable = !module.parameters().is_empty() || self.needs_grad[src.0];
        self.nodes.push(NodeKind::Module { src, module });
        self.activations.push(None);
        self.needs_grad.push(trainable);
        id
    }

    /// Add two nodes element-wise (dry/wet skip connection or parallel branch sum).
    pub fn add_sum(&mut self, lhs: NodeId, rhs: NodeId) -> NodeId {
        let id = NodeId(self.nodes.len());
        let trainable = self.needs_grad[lhs.0] || self.needs_grad[rhs.0];
        self.nodes.push(NodeKind::Add(lhs, rhs));
        self.activations.push(None);
        self.needs_grad.push(trainable);
        id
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
        for slot in &mut self.activations {
            *slot = None;
        }
        for (id, tensor) in inputs {
            self.activations[id.0] = Some(tensor.clone());
        }

        for idx in 0..=output_id.0 {
            match &self.nodes[idx] {
                NodeKind::Input => {
                    if self.activations[idx].is_none() {
                        return Err(AutodiffError::Message(format!(
                            "Graph::forward: missing value for input node {idx}"
                        )));
                    }
                }
                NodeKind::Module { src, module } => {
                    let x = self.activations[src.0].as_ref().ok_or_else(|| {
                        AutodiffError::Message(format!(
                            "Graph::forward: source node {} not evaluated",
                            src.0
                        ))
                    })?;
                    let y = module.forward(x)?;
                    self.activations[idx] = Some(y);
                }
                NodeKind::Add(lhs, rhs) => {
                    let a = self.activations[lhs.0].as_ref().ok_or_else(|| {
                        AutodiffError::Message(format!(
                            "Graph::forward: lhs node {} not evaluated",
                            lhs.0
                        ))
                    })?;
                    let b = self.activations[rhs.0].as_ref().ok_or_else(|| {
                        AutodiffError::Message(format!(
                            "Graph::forward: rhs node {} not evaluated",
                            rhs.0
                        ))
                    })?;
                    let sum = &a.data + &b.data;
                    self.activations[idx] = Some(DiffTensor::from_array(sum));
                }
            }
        }

        self.activations[output_id.0].clone().ok_or_else(|| {
            AutodiffError::Message(format!(
                "Graph::forward: output node {} missing",
                output_id.0
            ))
        })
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
        let n = output_id.0 + 1;
        let mut grads: Vec<Option<DiffTensor<T>>> = vec![None; n];
        grads[output_id.0] = Some(grad_output.clone());

        for idx in (0..n).rev() {
            let Some(g_out) = grads[idx].clone() else {
                continue;
            };
            if skip_non_trainable && !self.needs_grad[idx] {
                continue;
            }
            match &mut self.nodes[idx] {
                NodeKind::Input => {}
                NodeKind::Module { src, module } => {
                    let x = self.activations[src.0].as_ref().ok_or_else(|| {
                        AutodiffError::Message(format!(
                            "Graph::backward: missing forward activation for node {}",
                            src.0
                        ))
                    })?;
                    let y = self.activations[idx].as_ref().ok_or_else(|| {
                        AutodiffError::Message(format!(
                            "Graph::backward: missing forward activation for node {idx}"
                        ))
                    })?;
                    let g_in = module.backward(x, y, &g_out)?;
                    accumulate_grad(&mut grads[src.0], &g_in);
                }
                NodeKind::Add(lhs, rhs) => {
                    let lhs_idx = lhs.0;
                    let rhs_idx = rhs.0;
                    accumulate_grad(&mut grads[lhs_idx], &g_out);
                    accumulate_grad(&mut grads[rhs_idx], &g_out);
                }
            }
        }

        Ok(grads)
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

fn accumulate_grad<T: Scalar>(slot: &mut Option<DiffTensor<T>>, addend: &DiffTensor<T>) {
    if let Some(existing) = slot {
        existing.data += &addend.data;
    } else {
        *slot = Some(addend.clone());
    }
}

/// Ensure a complex tensor has exact zero imaginary parts at DC/Nyquist if needed.
#[allow(dead_code)]
fn _zero_complex<T: Scalar>() -> Complex<T> {
    Complex::new(T::zero(), T::zero())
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
