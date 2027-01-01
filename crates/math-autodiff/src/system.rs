//! System composition modules.

use ndarray::{Array3, ArrayD, IxDyn};
use num_complex::Complex;
use std::cell::RefCell;

use crate::error::AutodiffError;
use crate::module::{
    DiffModule, Scalar, copy_tensor_into, ensure_buffer, fnv1a_init, fnv1a_step,
    fold_module_param_fingerprint,
};
use crate::tensor::DiffTensor;

fn tensor_fingerprint<T: Scalar>(tensor: &DiffTensor<T>) -> u64 {
    let mut hash = fnv1a_init();
    for &dim in tensor.data.shape() {
        hash = fnv1a_step(hash, dim as u64);
    }
    if let Some(slice) = tensor.data.as_slice() {
        for value in slice {
            hash = fnv1a_step(hash, value.re.hash_bits());
            hash = fnv1a_step(hash, value.im.hash_bits());
        }
    } else {
        for value in &tensor.data {
            hash = fnv1a_step(hash, value.re.hash_bits());
            hash = fnv1a_step(hash, value.im.hash_bits());
        }
    }
    hash
}

fn parameter_fingerprint<T: Scalar + 'static>(modules: &[Box<dyn DiffModule<T>>]) -> u64 {
    let mut hash = fnv1a_init();
    for module in modules {
        hash = fold_module_param_fingerprint(module.as_ref(), hash);
    }
    hash
}

/// Elementwise sum `out = a + b` without allocating when `out` matches shape.
fn add_tensors_into<T: Scalar>(
    a: &DiffTensor<T>,
    b: &DiffTensor<T>,
    out: &mut DiffTensor<T>,
) -> Result<(), AutodiffError> {
    if a.data.shape() != b.data.shape() {
        return Err(AutodiffError::Message(format!(
            "tensor shape mismatch in elementwise add: {:?} vs {:?}",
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

struct SeriesWorkspace<T> {
    valid: bool,
    input_fingerprint: u64,
    output_fingerprint: u64,
    parameter_fingerprint: u64,
    intermediates: Vec<DiffTensor<T>>,
    grad_a: DiffTensor<T>,
    grad_b: DiffTensor<T>,
    h_acc: Array3<Complex<T>>,
    h_cur: Array3<Complex<T>>,
    h_next: Array3<Complex<T>>,
}

impl<T: Scalar> SeriesWorkspace<T> {
    fn new(len: usize) -> Self {
        let mut intermediates = Vec::with_capacity(len);
        for _ in 0..len {
            intermediates.push(DiffTensor::zeros(IxDyn(&[])));
        }
        Self {
            valid: false,
            input_fingerprint: 0,
            output_fingerprint: 0,
            parameter_fingerprint: 0,
            intermediates,
            grad_a: DiffTensor::zeros(IxDyn(&[])),
            grad_b: DiffTensor::zeros(IxDyn(&[])),
            h_acc: Array3::zeros((0, 0, 0)),
            h_cur: Array3::zeros((0, 0, 0)),
            h_next: Array3::zeros((0, 0, 0)),
        }
    }
}

/// Sequential composition of differentiable modules.
pub struct Series<T: 'static = f64> {
    modules: Vec<Box<dyn DiffModule<T>>>,
    nfft: usize,
    input_channels: usize,
    output_channels: usize,
    workspace: RefCell<SeriesWorkspace<T>>,
}

impl<T> std::fmt::Debug for Series<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Series")
            .field("nfft", &self.nfft)
            .field("input_channels", &self.input_channels)
            .field("output_channels", &self.output_channels)
            .field("module_count", &self.modules.len())
            .finish_non_exhaustive()
    }
}

impl<T: Scalar> Series<T> {
    /// Create a new series from a vector of modules.
    ///
    /// Verifies that all modules share the same number of frequency bins and
    /// that adjacent modules have compatible channel counts.
    ///
    /// # Errors
    ///
    /// Returns an error if the module list is empty or if compatibility checks
    /// fail.
    pub fn new(modules: Vec<Box<dyn DiffModule<T>>>) -> Result<Self, AutodiffError> {
        let Some(first) = modules.first() else {
            return Err(AutodiffError::Message(
                "Series: must contain at least one module".to_string(),
            ));
        };
        let nfft = first.n_bins();
        let input_channels = first.input_channels();
        let mut output_channels = first.output_channels();
        for (i, module) in modules.iter().enumerate().skip(1) {
            if module.n_bins() != nfft {
                return Err(AutodiffError::Message(format!(
                    "Series: module {} has {} bins, expected {}",
                    i,
                    module.n_bins(),
                    nfft
                )));
            }
            if module.input_channels() != output_channels {
                return Err(AutodiffError::Message(format!(
                    "Series: module {} expects {} input channels, previous module outputs {}",
                    i,
                    module.input_channels(),
                    output_channels
                )));
            }
            output_channels = module.output_channels();
        }
        let len = modules.len();
        Ok(Self {
            modules,
            nfft,
            input_channels,
            output_channels,
            workspace: RefCell::new(SeriesWorkspace::new(len)),
        })
    }

    /// Return the contained modules.
    #[must_use]
    pub fn modules(&self) -> &[Box<dyn DiffModule<T>>] {
        &self.modules
    }

    fn run_forward_into_workspace_slice(
        modules: &[Box<dyn DiffModule<T>>],
        input: &DiffTensor<T>,
        ws: &mut SeriesWorkspace<T>,
        param_fp: u64,
    ) -> Result<(), AutodiffError> {
        ws.valid = false;
        let (first_mod, rest_mods) = modules
            .split_first()
            .ok_or_else(|| AutodiffError::Message("Series: empty module list".to_string()))?;
        let first_out = ws.intermediates.first_mut().ok_or_else(|| {
            AutodiffError::Message("Series: empty intermediate workspace".to_string())
        })?;
        first_mod.forward_into(input, first_out)?;
        for (offset, module) in rest_mods.iter().enumerate() {
            let i = offset + 1;
            let (left, right) = ws.intermediates.split_at_mut_checked(i).ok_or_else(|| {
                AutodiffError::Message("Series: workspace length mismatch".to_string())
            })?;
            let prev = left.last().ok_or_else(|| {
                AutodiffError::Message("Series: missing previous intermediate".to_string())
            })?;
            let cur = right.first_mut().ok_or_else(|| {
                AutodiffError::Message("Series: missing current intermediate".to_string())
            })?;
            module.forward_into(prev, cur)?;
        }
        let last_out = ws.intermediates.last().ok_or_else(|| {
            AutodiffError::Message("Series: empty intermediate workspace".to_string())
        })?;
        ws.input_fingerprint = tensor_fingerprint(input);
        ws.output_fingerprint = tensor_fingerprint(last_out);
        ws.parameter_fingerprint = param_fp;
        ws.valid = true;
        Ok(())
    }
}

impl<T: Scalar> DiffModule<T> for Series<T> {
    fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError> {
        let mut out = DiffTensor::zeros(IxDyn(&[]));
        self.forward_into(input, &mut out)?;
        Ok(out)
    }

    fn forward_into(
        &self,
        input: &DiffTensor<T>,
        out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let param_fp = parameter_fingerprint(&self.modules);
        let mut ws_guard = self.workspace.borrow_mut();
        let ws = &mut *ws_guard;
        Self::run_forward_into_workspace_slice(&self.modules, input, ws, param_fp)?;
        if let Some(last_out) = ws.intermediates.last() {
            copy_tensor_into(last_out, out);
        }
        Ok(())
    }

    fn backward(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<DiffTensor<T>, AutodiffError> {
        let mut grad_input = DiffTensor::zeros(IxDyn(&[]));
        self.backward_into(input, output, grad_output, &mut grad_input)?;
        Ok(grad_input)
    }

    fn backward_into(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let ws = self.workspace.get_mut();
        let param_fp = parameter_fingerprint(&self.modules);
        let cache_hit = ws.valid
            && ws.input_fingerprint == tensor_fingerprint(input)
            && ws.output_fingerprint == tensor_fingerprint(output)
            && ws.parameter_fingerprint == param_fp;
        if !cache_hit {
            Self::run_forward_into_workspace_slice(&self.modules, input, ws, param_fp)?;
        }

        let len = self.modules.len();
        if len == 1 {
            if let (Some(m0), Some(out0)) = (self.modules.first_mut(), ws.intermediates.first()) {
                return m0.backward_into(input, out0, grad_output, grad_input_out);
            }
            return Ok(());
        }

        // Backpropagate in reverse using ping-pong workspace buffers.
        let last = len - 1;
        if let (Some(m_last), Some(in_last), Some(out_last)) = (
            self.modules.last_mut(),
            ws.intermediates.get(last - 1),
            ws.intermediates.last(),
        ) {
            m_last.backward_into(in_last, out_last, grad_output, &mut ws.grad_a)?;
        }
        let mut cur_in_a = true;
        for (i, module) in self.modules.iter_mut().enumerate().take(last).skip(1).rev() {
            if let (Some(in_i), Some(out_i)) =
                (ws.intermediates.get(i - 1), ws.intermediates.get(i))
            {
                if cur_in_a {
                    module.backward_into(in_i, out_i, &ws.grad_a, &mut ws.grad_b)?;
                } else {
                    module.backward_into(in_i, out_i, &ws.grad_b, &mut ws.grad_a)?;
                }
                cur_in_a = !cur_in_a;
            }
        }
        let grad_for_first = if cur_in_a { &ws.grad_a } else { &ws.grad_b };
        if let (Some(m0), Some(out0)) = (self.modules.first_mut(), ws.intermediates.first()) {
            return m0.backward_into(input, out0, grad_for_first, grad_input_out);
        }
        Ok(())
    }

    fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let Some(first_trainable) = self.modules.iter().position(|m| m.has_parameters()) else {
            return Ok(());
        };
        let ws = self.workspace.get_mut();
        let param_fp = parameter_fingerprint(&self.modules);
        let cache_hit = ws.valid
            && ws.input_fingerprint == tensor_fingerprint(input)
            && ws.output_fingerprint == tensor_fingerprint(output)
            && ws.parameter_fingerprint == param_fp;
        if !cache_hit {
            Self::run_forward_into_workspace_slice(&self.modules, input, ws, param_fp)?;
        }

        let last = self.modules.len() - 1;
        if first_trainable == last {
            let in_last = if last == 0 {
                input
            } else {
                ws.intermediates.get(last - 1).unwrap_or(input)
            };
            if let (Some(m_last), Some(out_last)) =
                (self.modules.last_mut(), ws.intermediates.last())
            {
                return m_last.backward_params_only(in_last, out_last, grad_output);
            }
            return Ok(());
        }

        if let (Some(m_last), Some(in_last), Some(out_last)) = (
            self.modules.last_mut(),
            ws.intermediates.get(last - 1),
            ws.intermediates.last(),
        ) {
            m_last.backward_into(in_last, out_last, grad_output, &mut ws.grad_a)?;
        }
        let mut cur_in_a = true;
        for (i, module) in self
            .modules
            .iter_mut()
            .enumerate()
            .take(last)
            .skip(first_trainable + 1)
            .rev()
        {
            if let (Some(in_i), Some(out_i)) =
                (ws.intermediates.get(i - 1), ws.intermediates.get(i))
            {
                if cur_in_a {
                    module.backward_into(in_i, out_i, &ws.grad_a, &mut ws.grad_b)?;
                } else {
                    module.backward_into(in_i, out_i, &ws.grad_b, &mut ws.grad_a)?;
                }
                cur_in_a = !cur_in_a;
            }
        }
        let in_first = if first_trainable == 0 {
            input
        } else {
            ws.intermediates.get(first_trainable - 1).unwrap_or(input)
        };
        let grad_for_first = if cur_in_a { &ws.grad_a } else { &ws.grad_b };
        if let (Some(m_first), Some(out_first)) = (
            self.modules.get_mut(first_trainable),
            ws.intermediates.get(first_trainable),
        ) {
            return m_first.backward_params_only(in_first, out_first, grad_for_first);
        }
        Ok(())
    }

    fn input_channels(&self) -> usize {
        self.input_channels
    }

    fn output_channels(&self) -> usize {
        self.output_channels
    }

    fn n_bins(&self) -> usize {
        self.nfft
    }

    fn parameters(&self) -> Vec<&ArrayD<T>> {
        self.modules
            .iter()
            .flat_map(|module| module.parameters())
            .collect()
    }

    fn parameters_mut(&mut self) -> Vec<&mut ArrayD<T>> {
        self.modules
            .iter_mut()
            .flat_map(|module| module.parameters_mut())
            .collect()
    }

    fn gradients(&self) -> Vec<&ArrayD<T>> {
        self.modules
            .iter()
            .flat_map(|module| module.gradients())
            .collect()
    }

    fn zero_grad(&mut self) {
        for module in &mut self.modules {
            module.zero_grad();
        }
    }

    fn fold_parameters(&self, visitor: &mut dyn FnMut(&ArrayD<T>)) {
        for module in &self.modules {
            module.fold_parameters(visitor);
        }
    }

    fn transfer_response_into(&self, out: &mut Array3<Complex<T>>) -> Result<bool, AutodiffError> {
        let Some((first, rest)) = self.modules.split_first() else {
            return Ok(false);
        };
        if rest.is_empty() {
            return first.transfer_response_into(out);
        }
        let mut ws_guard = self.workspace.borrow_mut();
        let ws = &mut *ws_guard;
        let nb = self.nfft;
        let first_dim = (nb, first.output_channels(), first.input_channels());
        if ws.h_acc.dim() != first_dim {
            ws.h_acc = Array3::zeros(first_dim);
        }
        if !first.transfer_response_into(&mut ws.h_acc)? {
            return Ok(false);
        }
        let n_in = self.input_channels;
        for module in rest {
            let mid = module.input_channels();
            let n_out = module.output_channels();
            let cur_dim = (nb, n_out, mid);
            if ws.h_cur.dim() != cur_dim {
                ws.h_cur = Array3::zeros(cur_dim);
            }
            if !module.transfer_response_into(&mut ws.h_cur)? {
                return Ok(false);
            }
            let next_dim = (nb, n_out, n_in);
            if ws.h_next.dim() != next_dim {
                ws.h_next = Array3::zeros(next_dim);
            }
            for f in 0..nb {
                for o in 0..n_out {
                    for i in 0..n_in {
                        let mut sum = Complex::new(T::zero(), T::zero());
                        for k in 0..mid {
                            sum += ws.h_cur[[f, o, k]] * ws.h_acc[[f, k, i]];
                        }
                        ws.h_next[[f, o, i]] = sum;
                    }
                }
            }
            std::mem::swap(&mut ws.h_acc, &mut ws.h_next);
        }
        if out.dim() != ws.h_acc.dim() {
            *out = Array3::zeros(ws.h_acc.dim());
        }
        out.assign(&ws.h_acc);
        Ok(true)
    }
}

struct ParallelWorkspace<T> {
    valid: bool,
    input_fingerprint: u64,
    output_fingerprint: u64,
    parameter_fingerprint: u64,
    output_a: DiffTensor<T>,
    output_b: DiffTensor<T>,
    grad_a: DiffTensor<T>,
    grad_b: DiffTensor<T>,
    h_a: Array3<Complex<T>>,
    h_b: Array3<Complex<T>>,
}

impl<T: Scalar> ParallelWorkspace<T> {
    fn new() -> Self {
        Self {
            valid: false,
            input_fingerprint: 0,
            output_fingerprint: 0,
            parameter_fingerprint: 0,
            output_a: DiffTensor::zeros(IxDyn(&[])),
            output_b: DiffTensor::zeros(IxDyn(&[])),
            grad_a: DiffTensor::zeros(IxDyn(&[])),
            grad_b: DiffTensor::zeros(IxDyn(&[])),
            h_a: Array3::zeros((0, 0, 0)),
            h_b: Array3::zeros((0, 0, 0)),
        }
    }
}

/// Parallel composition of two differentiable modules.
///
/// Both branches receive the same input and their outputs are summed
/// element-wise. The branches must share the same number of frequency bins,
/// input channels, and output channels.
pub struct Parallel<T: 'static = f64> {
    branch_a: Box<dyn DiffModule<T>>,
    branch_b: Box<dyn DiffModule<T>>,
    nfft: usize,
    input_channels: usize,
    output_channels: usize,
    workspace: RefCell<ParallelWorkspace<T>>,
}

impl<T> std::fmt::Debug for Parallel<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Parallel")
            .field("nfft", &self.nfft)
            .field("input_channels", &self.input_channels)
            .field("output_channels", &self.output_channels)
            .finish_non_exhaustive()
    }
}

fn parallel_parameter_fingerprint<T: Scalar + 'static>(
    branch_a: &dyn DiffModule<T>,
    branch_b: &dyn DiffModule<T>,
) -> u64 {
    let hash = fold_module_param_fingerprint(branch_a, fnv1a_init());
    fold_module_param_fingerprint(branch_b, hash)
}

impl<T: Scalar> Parallel<T> {
    /// Create a new parallel combiner from two branches.
    ///
    /// # Errors
    ///
    /// Returns an error if the branches do not share the same number of bins,
    /// input channels, or output channels.
    pub fn new(
        branch_a: Box<dyn DiffModule<T>>,
        branch_b: Box<dyn DiffModule<T>>,
    ) -> Result<Self, AutodiffError> {
        if branch_a.n_bins() != branch_b.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Parallel: branch_a has {} bins, branch_b has {}",
                branch_a.n_bins(),
                branch_b.n_bins()
            )));
        }
        if branch_a.input_channels() != branch_b.input_channels() {
            return Err(AutodiffError::Message(format!(
                "Parallel: branch_a has {} input channels, branch_b has {}",
                branch_a.input_channels(),
                branch_b.input_channels()
            )));
        }
        if branch_a.output_channels() != branch_b.output_channels() {
            return Err(AutodiffError::Message(format!(
                "Parallel: branch_a has {} output channels, branch_b has {}",
                branch_a.output_channels(),
                branch_b.output_channels()
            )));
        }
        Ok(Self {
            nfft: branch_a.n_bins(),
            input_channels: branch_a.input_channels(),
            output_channels: branch_a.output_channels(),
            branch_a,
            branch_b,
            workspace: RefCell::new(ParallelWorkspace::new()),
        })
    }

    /// Return the contained branches.
    #[must_use]
    pub fn branches(&self) -> (&dyn DiffModule<T>, &dyn DiffModule<T>) {
        (self.branch_a.as_ref(), self.branch_b.as_ref())
    }
}

impl<T: Scalar> DiffModule<T> for Parallel<T> {
    fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError> {
        let mut out = DiffTensor::zeros(IxDyn(&[]));
        self.forward_into(input, &mut out)?;
        Ok(out)
    }

    fn forward_into(
        &self,
        input: &DiffTensor<T>,
        out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let param_fp =
            parallel_parameter_fingerprint(self.branch_a.as_ref(), self.branch_b.as_ref());
        let mut ws_guard = self.workspace.borrow_mut();
        let ws = &mut *ws_guard;
        ws.valid = false;
        self.branch_a.forward_into(input, &mut ws.output_a)?;
        self.branch_b.forward_into(input, &mut ws.output_b)?;
        add_tensors_into(&ws.output_a, &ws.output_b, out)?;
        ws.input_fingerprint = tensor_fingerprint(input);
        ws.output_fingerprint = tensor_fingerprint(out);
        ws.parameter_fingerprint = param_fp;
        ws.valid = true;
        Ok(())
    }

    fn backward(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<DiffTensor<T>, AutodiffError> {
        let mut grad_input = DiffTensor::zeros(IxDyn(&[]));
        self.backward_into(input, output, grad_output, &mut grad_input)?;
        Ok(grad_input)
    }

    fn backward_into(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let param_fp =
            parallel_parameter_fingerprint(self.branch_a.as_ref(), self.branch_b.as_ref());
        let ws = self.workspace.get_mut();
        let cache_hit = ws.valid
            && ws.input_fingerprint == tensor_fingerprint(input)
            && ws.output_fingerprint == tensor_fingerprint(output)
            && ws.parameter_fingerprint == param_fp;
        if !cache_hit {
            ws.valid = false;
            self.branch_a.forward_into(input, &mut ws.output_a)?;
            self.branch_b.forward_into(input, &mut ws.output_b)?;
            add_tensors_into(&ws.output_a, &ws.output_b, &mut ws.grad_a)?;
            ws.input_fingerprint = tensor_fingerprint(input);
            ws.output_fingerprint = tensor_fingerprint(&ws.grad_a);
            ws.parameter_fingerprint = param_fp;
            ws.valid = true;
        }
        self.branch_a
            .backward_into(input, &ws.output_a, grad_output, &mut ws.grad_a)?;
        self.branch_b
            .backward_into(input, &ws.output_b, grad_output, &mut ws.grad_b)?;
        add_tensors_into(&ws.grad_a, &ws.grad_b, grad_input_out)
    }

    fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let param_fp =
            parallel_parameter_fingerprint(self.branch_a.as_ref(), self.branch_b.as_ref());
        let ws = self.workspace.get_mut();
        let cache_hit = ws.valid
            && ws.input_fingerprint == tensor_fingerprint(input)
            && ws.output_fingerprint == tensor_fingerprint(output)
            && ws.parameter_fingerprint == param_fp;
        if !cache_hit {
            ws.valid = false;
            self.branch_a.forward_into(input, &mut ws.output_a)?;
            self.branch_b.forward_into(input, &mut ws.output_b)?;
            add_tensors_into(&ws.output_a, &ws.output_b, &mut ws.grad_a)?;
            ws.input_fingerprint = tensor_fingerprint(input);
            ws.output_fingerprint = tensor_fingerprint(&ws.grad_a);
            ws.parameter_fingerprint = param_fp;
            ws.valid = true;
        }
        self.branch_a
            .backward_params_only(input, &ws.output_a, grad_output)?;
        self.branch_b
            .backward_params_only(input, &ws.output_b, grad_output)
    }

    fn input_channels(&self) -> usize {
        self.input_channels
    }

    fn output_channels(&self) -> usize {
        self.output_channels
    }

    fn n_bins(&self) -> usize {
        self.nfft
    }

    fn parameters(&self) -> Vec<&ArrayD<T>> {
        self.branch_a
            .parameters()
            .into_iter()
            .chain(self.branch_b.parameters())
            .collect()
    }

    fn parameters_mut(&mut self) -> Vec<&mut ArrayD<T>> {
        let mut params_a = self.branch_a.parameters_mut();
        let mut params_b = self.branch_b.parameters_mut();
        let mut params = Vec::with_capacity(params_a.len() + params_b.len());
        params.append(&mut params_a);
        params.append(&mut params_b);
        params
    }

    fn gradients(&self) -> Vec<&ArrayD<T>> {
        self.branch_a
            .gradients()
            .into_iter()
            .chain(self.branch_b.gradients())
            .collect()
    }

    fn zero_grad(&mut self) {
        self.branch_a.zero_grad();
        self.branch_b.zero_grad();
    }

    fn fold_parameters(&self, visitor: &mut dyn FnMut(&ArrayD<T>)) {
        self.branch_a.fold_parameters(visitor);
        self.branch_b.fold_parameters(visitor);
    }

    fn transfer_response_into(&self, out: &mut Array3<Complex<T>>) -> Result<bool, AutodiffError> {
        let mut ws_guard = self.workspace.borrow_mut();
        let ws = &mut *ws_guard;
        let dim = (self.nfft, self.output_channels, self.input_channels);
        if ws.h_a.dim() != dim {
            ws.h_a = Array3::zeros(dim);
        }
        if ws.h_b.dim() != dim {
            ws.h_b = Array3::zeros(dim);
        }
        if !self.branch_a.transfer_response_into(&mut ws.h_a)? {
            return Ok(false);
        }
        if !self.branch_b.transfer_response_into(&mut ws.h_b)? {
            return Ok(false);
        }
        if out.dim() != dim {
            *out = Array3::zeros(dim);
        }
        if let (Some(sa), Some(sb), Some(so)) =
            (ws.h_a.as_slice(), ws.h_b.as_slice(), out.as_slice_mut())
        {
            for ((dst, &va), &vb) in so.iter_mut().zip(sa.iter()).zip(sb.iter()) {
                *dst = va + vb;
            }
        } else {
            ndarray::Zip::from(out)
                .and(&ws.h_a)
                .and(&ws.h_b)
                .for_each(|o, &va, &vb| *o = va + vb);
        }
        Ok(true)
    }
}

struct ShellWorkspace<T> {
    valid: bool,
    input_fingerprint: u64,
    output_fingerprint: u64,
    parameter_fingerprint: u64,
    x1: DiffTensor<T>,
    x2: DiffTensor<T>,
    x3: DiffTensor<T>,
    grad_x2: DiffTensor<T>,
    grad_x1: DiffTensor<T>,
}

impl<T: Scalar> ShellWorkspace<T> {
    fn new() -> Self {
        Self {
            valid: false,
            input_fingerprint: 0,
            output_fingerprint: 0,
            parameter_fingerprint: 0,
            x1: DiffTensor::zeros(IxDyn(&[])),
            x2: DiffTensor::zeros(IxDyn(&[])),
            x3: DiffTensor::zeros(IxDyn(&[])),
            grad_x2: DiffTensor::zeros(IxDyn(&[])),
            grad_x1: DiffTensor::zeros(IxDyn(&[])),
        }
    }
}

fn shell_parameter_fingerprint<T: Scalar + 'static>(
    input_layer: &dyn DiffModule<T>,
    core: &dyn DiffModule<T>,
    output_layer: &dyn DiffModule<T>,
) -> u64 {
    let mut hash = fnv1a_init();
    hash = fold_module_param_fingerprint(input_layer, hash);
    hash = fold_module_param_fingerprint(core, hash);
    fold_module_param_fingerprint(output_layer, hash)
}

/// Shell composition: input layer, core, and output layer.
pub struct Shell<T: 'static = f64> {
    /// Input transformation layer.
    pub input_layer: Box<dyn DiffModule<T>>,
    /// Differentiable core whose parameters are optimized.
    pub core: Box<dyn DiffModule<T>>,
    /// Output transformation layer.
    pub output_layer: Box<dyn DiffModule<T>>,
    workspace: RefCell<ShellWorkspace<T>>,
}

impl<T> std::fmt::Debug for Shell<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shell")
            .field("input_layer", &"<dyn DiffModule>")
            .field("core", &"<dyn DiffModule>")
            .field("output_layer", &"<dyn DiffModule>")
            .finish()
    }
}

impl<T: Scalar> Shell<T> {
    /// Create a new shell.
    ///
    /// # Errors
    ///
    /// Returns an error if channel or frequency-bin dimensions are incompatible.
    pub fn new(
        input_layer: Box<dyn DiffModule<T>>,
        core: Box<dyn DiffModule<T>>,
        output_layer: Box<dyn DiffModule<T>>,
    ) -> Result<Self, AutodiffError> {
        if input_layer.n_bins() != core.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Shell: input_layer has {} bins, core has {}",
                input_layer.n_bins(),
                core.n_bins()
            )));
        }
        if core.n_bins() != output_layer.n_bins() {
            return Err(AutodiffError::Message(format!(
                "Shell: core has {} bins, output_layer has {}",
                core.n_bins(),
                output_layer.n_bins()
            )));
        }
        if input_layer.output_channels() != core.input_channels() {
            return Err(AutodiffError::Message(format!(
                "Shell: input_layer outputs {} channels, core expects {}",
                input_layer.output_channels(),
                core.input_channels()
            )));
        }
        if core.output_channels() != output_layer.input_channels() {
            return Err(AutodiffError::Message(format!(
                "Shell: core outputs {} channels, output_layer expects {}",
                core.output_channels(),
                output_layer.input_channels()
            )));
        }
        Ok(Self {
            input_layer,
            core,
            output_layer,
            workspace: RefCell::new(ShellWorkspace::new()),
        })
    }

    /// Forward pass: `input_layer -> core -> output_layer`.
    ///
    /// # Errors
    ///
    /// Returns an error if any sub-module operation fails.
    pub fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError> {
        let mut out = DiffTensor::zeros(IxDyn(&[]));
        self.forward_into(input, &mut out)?;
        Ok(out)
    }

    /// Zero-allocation steady-state forward pass writing into `out`.
    ///
    /// # Errors
    ///
    /// Returns an error if any sub-module operation fails.
    pub fn forward_into(
        &self,
        input: &DiffTensor<T>,
        out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let param_fp = shell_parameter_fingerprint(
            self.input_layer.as_ref(),
            self.core.as_ref(),
            self.output_layer.as_ref(),
        );
        let mut ws_guard = self.workspace.borrow_mut();
        let ws = &mut *ws_guard;
        ws.valid = false;
        self.input_layer.forward_into(input, &mut ws.x1)?;
        self.core.forward_into(&ws.x1, &mut ws.x2)?;
        self.output_layer.forward_into(&ws.x2, &mut ws.x3)?;
        copy_tensor_into(&ws.x3, out);
        ws.input_fingerprint = tensor_fingerprint(input);
        ws.output_fingerprint = tensor_fingerprint(&ws.x3);
        ws.parameter_fingerprint = param_fp;
        ws.valid = true;
        Ok(())
    }

    /// Backward pass through the shell.
    ///
    /// Reuses cached forward intermediates when input, output, and parameters
    /// match the last `forward` call; otherwise recomputes and warms the cache.
    ///
    /// # Errors
    ///
    /// Returns an error if any sub-module operation fails.
    pub fn backward(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<DiffTensor<T>, AutodiffError> {
        let mut grad_input = DiffTensor::zeros(IxDyn(&[]));
        self.backward_into(input, output, grad_output, &mut grad_input)?;
        Ok(grad_input)
    }

    /// Zero-allocation steady-state backward pass writing `dLoss/dInput` into `grad_input_out`.
    ///
    /// # Errors
    ///
    /// Returns an error if any sub-module operation fails.
    pub fn backward_into(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let param_fp = shell_parameter_fingerprint(
            self.input_layer.as_ref(),
            self.core.as_ref(),
            self.output_layer.as_ref(),
        );
        let ws = self.workspace.get_mut();
        let cache_hit = ws.valid
            && ws.input_fingerprint == tensor_fingerprint(input)
            && ws.output_fingerprint == tensor_fingerprint(output)
            && ws.parameter_fingerprint == param_fp;
        if !cache_hit {
            ws.valid = false;
            self.input_layer.forward_into(input, &mut ws.x1)?;
            self.core.forward_into(&ws.x1, &mut ws.x2)?;
            self.output_layer.forward_into(&ws.x2, &mut ws.x3)?;
            ws.input_fingerprint = tensor_fingerprint(input);
            ws.output_fingerprint = tensor_fingerprint(&ws.x3);
            ws.parameter_fingerprint = param_fp;
            ws.valid = true;
        }
        self.output_layer
            .backward_into(&ws.x2, &ws.x3, grad_output, &mut ws.grad_x2)?;
        self.core
            .backward_into(&ws.x1, &ws.x2, &ws.grad_x2, &mut ws.grad_x1)?;
        self.input_layer
            .backward_into(input, &ws.x1, &ws.grad_x1, grad_input_out)
    }

    /// Backward pass that only populates parameter gradients, skipping
    /// `input_layer.backward` (e.g. a parameterless `Fft` front-end) whenever
    /// `input_layer` has no trainable parameters.
    ///
    /// # Errors
    ///
    /// Returns an error if any sub-module operation fails.
    pub fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        let param_fp = shell_parameter_fingerprint(
            self.input_layer.as_ref(),
            self.core.as_ref(),
            self.output_layer.as_ref(),
        );
        let input_has_params = self.input_layer.has_parameters();
        let core_has_params = self.core.has_parameters();
        let ws = self.workspace.get_mut();
        let cache_hit = ws.valid
            && ws.input_fingerprint == tensor_fingerprint(input)
            && ws.output_fingerprint == tensor_fingerprint(output)
            && ws.parameter_fingerprint == param_fp;
        if !cache_hit {
            ws.valid = false;
            self.input_layer.forward_into(input, &mut ws.x1)?;
            self.core.forward_into(&ws.x1, &mut ws.x2)?;
            self.output_layer.forward_into(&ws.x2, &mut ws.x3)?;
            ws.input_fingerprint = tensor_fingerprint(input);
            ws.output_fingerprint = tensor_fingerprint(&ws.x3);
            ws.parameter_fingerprint = param_fp;
            ws.valid = true;
        }
        if !input_has_params && !core_has_params {
            return self
                .output_layer
                .backward_params_only(&ws.x2, &ws.x3, grad_output);
        }
        self.output_layer
            .backward_into(&ws.x2, &ws.x3, grad_output, &mut ws.grad_x2)?;
        if !input_has_params {
            return self.core.backward_params_only(&ws.x1, &ws.x2, &ws.grad_x2);
        }
        self.core
            .backward_into(&ws.x1, &ws.x2, &ws.grad_x2, &mut ws.grad_x1)?;
        self.input_layer
            .backward_params_only(input, &ws.x1, &ws.grad_x1)
    }

    /// Zero gradients in all parameter-bearing sub-modules.
    pub fn zero_grad(&mut self) {
        self.input_layer.zero_grad();
        self.core.zero_grad();
        self.output_layer.zero_grad();
    }

    /// Return parameter tensors from all parameter-bearing sub-modules.
    #[must_use]
    pub fn parameters(&self) -> Vec<&ArrayD<T>> {
        let mut params = Vec::new();
        params.extend(self.input_layer.parameters());
        params.extend(self.core.parameters());
        params.extend(self.output_layer.parameters());
        params
    }

    /// Return mutable parameter tensors from all parameter-bearing sub-modules.
    #[must_use]
    pub fn parameters_mut(&mut self) -> Vec<&mut ArrayD<T>> {
        let mut params = Vec::new();
        params.extend(self.input_layer.parameters_mut());
        params.extend(self.core.parameters_mut());
        params.extend(self.output_layer.parameters_mut());
        params
    }

    /// Return gradient tensors from all parameter-bearing sub-modules.
    #[must_use]
    pub fn gradients(&self) -> Vec<&ArrayD<T>> {
        let mut grads = Vec::new();
        grads.extend(self.input_layer.gradients());
        grads.extend(self.core.gradients());
        grads.extend(self.output_layer.gradients());
        grads
    }

    /// Compute the complex frequency response of the core module.
    ///
    /// Queries [`DiffModule::transfer_response_into`] directly on the core
    /// module to avoid fabricating an identity spectrum when the core is LTI,
    /// falling back to probing `core.forward` with a unit-impulse spectrum
    /// otherwise. Returns shape `(n_bins, n_out, n_in)`.
    ///
    /// # Errors
    ///
    /// Returns an error if the core evaluation fails.
    pub fn get_freq_response(&self) -> Result<DiffTensor<T>, AutodiffError> {
        let n_in = self.core.input_channels();
        let n_out = self.core.output_channels();
        let n_bins = self.core.n_bins();

        let mut h = Array3::zeros((n_bins, n_out, n_in));
        if self.core.transfer_response_into(&mut h)? {
            return Ok(DiffTensor::from_array(h.into_dyn()));
        }

        // Fallback: build an identity spectrum input[in_ch, f, in_ch] = 1 for all f.
        let mut input_data = ArrayD::zeros(IxDyn(&[n_in, n_bins, n_in]));
        for in_ch in 0..n_in {
            for f in 0..n_bins {
                input_data[[in_ch, f, in_ch]] = Complex::new(T::one(), T::zero());
            }
        }
        let input = DiffTensor::from_array(input_data);
        let output = self.core.forward(&input)?;
        let output_shape = output.data.shape();
        if output_shape != [n_in, n_bins, n_out] {
            return Err(AutodiffError::Message(format!(
                "Shell::get_freq_response: unexpected core output shape {:?}, expected {:?}",
                output_shape,
                [n_in, n_bins, n_out]
            )));
        }

        // Permute (n_in, n_bins, n_out) -> (n_bins, n_out, n_in).
        let mut response = ArrayD::zeros(IxDyn(&[n_bins, n_out, n_in]));
        for in_ch in 0..n_in {
            for f in 0..n_bins {
                for out_ch in 0..n_out {
                    response[[f, out_ch, in_ch]] = output.data[[in_ch, f, out_ch]];
                }
            }
        }

        Ok(DiffTensor::from_array(response))
    }
}

impl<T: Scalar> DiffModule<T> for Shell<T> {
    fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError> {
        Shell::forward(self, input)
    }

    fn forward_into(
        &self,
        input: &DiffTensor<T>,
        out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        Shell::forward_into(self, input, out)
    }

    fn backward(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<DiffTensor<T>, AutodiffError> {
        Shell::backward(self, input, output, grad_output)
    }

    fn backward_into(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        Shell::backward_into(self, input, output, grad_output, grad_input_out)
    }

    fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError> {
        Shell::backward_params_only(self, input, output, grad_output)
    }

    fn input_channels(&self) -> usize {
        self.input_layer.input_channels()
    }

    fn output_channels(&self) -> usize {
        self.output_layer.output_channels()
    }

    fn n_bins(&self) -> usize {
        self.core.n_bins()
    }

    fn parameters(&self) -> Vec<&ArrayD<T>> {
        Shell::parameters(self)
    }

    fn parameters_mut(&mut self) -> Vec<&mut ArrayD<T>> {
        Shell::parameters_mut(self)
    }

    fn gradients(&self) -> Vec<&ArrayD<T>> {
        Shell::gradients(self)
    }

    fn zero_grad(&mut self) {
        Shell::zero_grad(self);
    }

    fn fold_parameters(&self, visitor: &mut dyn FnMut(&ArrayD<T>)) {
        self.input_layer.fold_parameters(visitor);
        self.core.fold_parameters(visitor);
        self.output_layer.fold_parameters(visitor);
    }
}
