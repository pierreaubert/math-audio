//! System composition modules.

use ndarray::ArrayD;
use num_complex::Complex;
use std::cell::RefCell;

use crate::error::AutodiffError;
use crate::module::{DiffModule, Scalar, fnv1a_init, fnv1a_step};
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
        for parameter in module.parameters() {
            for &dim in parameter.shape() {
                hash = fnv1a_step(hash, dim as u64);
            }
            if let Some(slice) = parameter.as_slice() {
                for &value in slice {
                    hash = fnv1a_step(hash, value.hash_bits());
                }
            } else {
                for &value in parameter {
                    hash = fnv1a_step(hash, value.hash_bits());
                }
            }
        }
    }
    hash
}

struct SeriesCache<T> {
    input_fingerprint: u64,
    output_fingerprint: u64,
    parameter_fingerprint: u64,
    intermediates: Vec<DiffTensor<T>>,
}

/// Sequential composition of differentiable modules.
pub struct Series<T: 'static = f64> {
    modules: Vec<Box<dyn DiffModule<T>>>,
    nfft: usize,
    input_channels: usize,
    output_channels: usize,
    forward_cache: RefCell<Option<SeriesCache<T>>>,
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
        if modules.is_empty() {
            return Err(AutodiffError::Message(
                "Series: must contain at least one module".to_string(),
            ));
        }
        let nfft = modules[0].n_bins();
        let input_channels = modules[0].input_channels();
        let mut output_channels = modules[0].output_channels();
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
        Ok(Self {
            modules,
            nfft,
            input_channels,
            output_channels,
            forward_cache: RefCell::new(None),
        })
    }

    /// Return the contained modules.
    #[must_use]
    pub fn modules(&self) -> &[Box<dyn DiffModule<T>>] {
        &self.modules
    }
}

impl<T: Scalar> DiffModule<T> for Series<T> {
    fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError> {
        // The first module reads `input` directly (no initial clone) and each
        // subsequent output is moved into `intermediates` via `mem::replace`,
        // so only the final output shared with the caller needs a clone to
        // warm the forward cache. A warm cache lets `backward` skip its
        // recompute path on the very first step.
        let mut intermediates = Vec::with_capacity(self.modules.len());
        let mut x = self.modules[0].forward(input)?;
        for module in self.modules.iter().skip(1) {
            let y = module.forward(&x)?;
            intermediates.push(std::mem::replace(&mut x, y));
        }
        intermediates.push(x.clone());
        let input_fingerprint = tensor_fingerprint(input);
        let output_fingerprint = tensor_fingerprint(&x);
        let parameter_fingerprint = parameter_fingerprint(&self.modules);
        *self.forward_cache.borrow_mut() = Some(SeriesCache {
            input_fingerprint,
            output_fingerprint,
            parameter_fingerprint,
            intermediates,
        });
        Ok(x)
    }

    fn backward(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<DiffTensor<T>, AutodiffError> {
        let current_parameter_fingerprint = parameter_fingerprint(&self.modules);
        let cache = self.forward_cache.borrow_mut().take();
        let intermediates = cache
            .filter(|cache| {
                cache.input_fingerprint == tensor_fingerprint(input)
                    && cache.output_fingerprint == tensor_fingerprint(output)
                    && cache.parameter_fingerprint == current_parameter_fingerprint
            })
            .map_or_else(Vec::new, |cache| cache.intermediates);
        let intermediates = if intermediates.is_empty() {
            // Cold cache (e.g. `backward` without a preceding `forward`):
            // recompute, then re-warm the cache so a repeated `backward`
            // does not pay the recompute again.
            let mut recomputed = Vec::with_capacity(self.modules.len());
            let mut x = self.modules[0].forward(input)?;
            for module in self.modules.iter().skip(1) {
                let y = module.forward(&x)?;
                recomputed.push(std::mem::replace(&mut x, y));
            }
            recomputed.push(x.clone());
            *self.forward_cache.borrow_mut() = Some(SeriesCache {
                input_fingerprint: tensor_fingerprint(input),
                output_fingerprint: tensor_fingerprint(&x),
                parameter_fingerprint: current_parameter_fingerprint,
                intermediates: recomputed.clone(),
            });
            recomputed
        } else {
            intermediates
        };

        // Backpropagate in reverse order.
        let mut grad = grad_output.clone();
        for (i, module) in self.modules.iter_mut().enumerate().rev() {
            let in_i = if i == 0 { input } else { &intermediates[i - 1] };
            let out_i = &intermediates[i];
            grad = module.backward(in_i, out_i, &grad)?;
        }
        Ok(grad)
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
}

struct ParallelCache<T> {
    input_fingerprint: u64,
    output_fingerprint: u64,
    parameter_fingerprint: u64,
    output_a: DiffTensor<T>,
    output_b: DiffTensor<T>,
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
    forward_cache: RefCell<Option<ParallelCache<T>>>,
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
    let mut hash = fnv1a_init();
    for branch in [branch_a, branch_b] {
        for parameter in branch.parameters() {
            for &dim in parameter.shape() {
                hash = fnv1a_step(hash, dim as u64);
            }
            if let Some(slice) = parameter.as_slice() {
                for &value in slice {
                    hash = fnv1a_step(hash, value.hash_bits());
                }
            } else {
                for &value in parameter {
                    hash = fnv1a_step(hash, value.hash_bits());
                }
            }
        }
    }
    hash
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
            forward_cache: RefCell::new(None),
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
        let out_a = self.branch_a.forward(input)?;
        let out_b = self.branch_b.forward(input)?;
        let output = DiffTensor::from_array(&out_a.data + &out_b.data);
        // Branch outputs move into the cache (no clones); a warm cache lets
        // `backward` skip its recompute path on the very first step.
        *self.forward_cache.borrow_mut() = Some(ParallelCache {
            input_fingerprint: tensor_fingerprint(input),
            output_fingerprint: tensor_fingerprint(&output),
            parameter_fingerprint: parallel_parameter_fingerprint(
                self.branch_a.as_ref(),
                self.branch_b.as_ref(),
            ),
            output_a: out_a,
            output_b: out_b,
        });
        Ok(output)
    }

    fn backward(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<DiffTensor<T>, AutodiffError> {
        let parameter_fingerprint =
            parallel_parameter_fingerprint(self.branch_a.as_ref(), self.branch_b.as_ref());
        let cache = self.forward_cache.borrow_mut().take();
        let cached_outputs = cache
            .filter(|cache| {
                cache.input_fingerprint == tensor_fingerprint(input)
                    && cache.output_fingerprint == tensor_fingerprint(output)
                    && cache.parameter_fingerprint == parameter_fingerprint
            })
            .map(|cache| (cache.output_a, cache.output_b));
        let (out_a, out_b) = if let Some(outputs) = cached_outputs {
            outputs
        } else {
            // Cold cache: recompute, then re-warm so a repeated `backward`
            // does not pay the recompute again.
            let out_a = self.branch_a.forward(input)?;
            let out_b = self.branch_b.forward(input)?;
            let recomputed_output = DiffTensor::from_array(&out_a.data + &out_b.data);
            *self.forward_cache.borrow_mut() = Some(ParallelCache {
                input_fingerprint: tensor_fingerprint(input),
                output_fingerprint: tensor_fingerprint(&recomputed_output),
                parameter_fingerprint,
                output_a: out_a.clone(),
                output_b: out_b.clone(),
            });
            (out_a, out_b)
        };
        let grad_input_a = self.branch_a.backward(input, &out_a, grad_output)?;
        let grad_input_b = self.branch_b.backward(input, &out_b, grad_output)?;
        Ok(DiffTensor::from_array(
            &grad_input_a.data + &grad_input_b.data,
        ))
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
}

struct ShellCache<T> {
    input_fingerprint: u64,
    output_fingerprint: u64,
    parameter_fingerprint: u64,
    x1: DiffTensor<T>,
    x2: DiffTensor<T>,
    x3: DiffTensor<T>,
}

fn shell_parameter_fingerprint<T: Scalar + 'static>(
    input_layer: &dyn DiffModule<T>,
    core: &dyn DiffModule<T>,
    output_layer: &dyn DiffModule<T>,
) -> u64 {
    let mut hash = fnv1a_init();
    for layer in [input_layer, core, output_layer] {
        for parameter in layer.parameters() {
            for &dim in parameter.shape() {
                hash = fnv1a_step(hash, dim as u64);
            }
            if let Some(slice) = parameter.as_slice() {
                for &value in slice {
                    hash = fnv1a_step(hash, value.hash_bits());
                }
            } else {
                for &value in parameter {
                    hash = fnv1a_step(hash, value.hash_bits());
                }
            }
        }
    }
    hash
}

/// Shell composition: input layer, core, and output layer.
pub struct Shell<T: 'static = f64> {
    /// Input transformation layer.
    pub input_layer: Box<dyn DiffModule<T>>,
    /// Differentiable core whose parameters are optimized.
    pub core: Box<dyn DiffModule<T>>,
    /// Output transformation layer.
    pub output_layer: Box<dyn DiffModule<T>>,
    forward_cache: RefCell<Option<ShellCache<T>>>,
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
            forward_cache: RefCell::new(None),
        })
    }

    /// Forward pass: `input_layer -> core -> output_layer`.
    ///
    /// # Errors
    ///
    /// Returns an error if any sub-module operation fails.
    pub fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError> {
        let x1 = self.input_layer.forward(input)?;
        let x2 = self.core.forward(&x1)?;
        let x3 = self.output_layer.forward(&x2)?;
        *self.forward_cache.borrow_mut() = Some(ShellCache {
            input_fingerprint: tensor_fingerprint(input),
            output_fingerprint: tensor_fingerprint(&x3),
            parameter_fingerprint: shell_parameter_fingerprint(
                self.input_layer.as_ref(),
                self.core.as_ref(),
                self.output_layer.as_ref(),
            ),
            x1,
            x2,
            x3: x3.clone(),
        });
        Ok(x3)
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
        let param_fp = shell_parameter_fingerprint(
            self.input_layer.as_ref(),
            self.core.as_ref(),
            self.output_layer.as_ref(),
        );
        let cache = self.forward_cache.borrow_mut().take();
        let cached = cache
            .filter(|c| {
                c.input_fingerprint == tensor_fingerprint(input)
                    && c.output_fingerprint == tensor_fingerprint(output)
                    && c.parameter_fingerprint == param_fp
            })
            .map(|c| (c.x1, c.x2, c.x3));
        let (x1, x2, x3) = if let Some(tensors) = cached {
            tensors
        } else {
            let x1 = self.input_layer.forward(input)?;
            let x2 = self.core.forward(&x1)?;
            let x3 = self.output_layer.forward(&x2)?;
            *self.forward_cache.borrow_mut() = Some(ShellCache {
                input_fingerprint: tensor_fingerprint(input),
                output_fingerprint: tensor_fingerprint(&x3),
                parameter_fingerprint: param_fp,
                x1: x1.clone(),
                x2: x2.clone(),
                x3: x3.clone(),
            });
            (x1, x2, x3)
        };

        let grad_x2 = self.output_layer.backward(&x2, &x3, grad_output)?;
        let grad_x1 = self.core.backward(&x1, &x2, &grad_x2)?;
        self.input_layer.backward(input, &x1, &grad_x1)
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
        let cache = self.forward_cache.borrow_mut().take();
        let cached = cache
            .filter(|c| {
                c.input_fingerprint == tensor_fingerprint(input)
                    && c.output_fingerprint == tensor_fingerprint(output)
                    && c.parameter_fingerprint == param_fp
            })
            .map(|c| (c.x1, c.x2, c.x3));
        let (x1, x2, x3) = if let Some(tensors) = cached {
            tensors
        } else {
            let x1 = self.input_layer.forward(input)?;
            let x2 = self.core.forward(&x1)?;
            let x3 = self.output_layer.forward(&x2)?;
            (x1, x2, x3)
        };

        let grad_x2 = self.output_layer.backward(&x2, &x3, grad_output)?;
        let grad_x1 = self.core.backward(&x1, &x2, &grad_x2)?;
        if !self.input_layer.parameters().is_empty() {
            let _ = self.input_layer.backward(input, &x1, &grad_x1)?;
        }
        Ok(())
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
    /// Builds a unit-impulse spectrum for each input channel, runs only the
    /// core (ignoring input/output layers), and returns the response with
    /// shape `(n_bins, n_out, n_in)`.
    ///
    /// # Errors
    ///
    /// Returns an error if the core forward pass fails.
    pub fn get_freq_response(&self) -> Result<DiffTensor<T>, AutodiffError> {
        let n_in = self.core.input_channels();
        let n_out = self.core.output_channels();
        let n_bins = self.core.n_bins();

        // Build an identity spectrum: input[in_ch, f, in_ch] = 1 for all f.
        let mut input_data = ArrayD::zeros(ndarray::IxDyn(&[n_in, n_bins, n_in]));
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
        let mut response = ArrayD::zeros(ndarray::IxDyn(&[n_bins, n_out, n_in]));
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
