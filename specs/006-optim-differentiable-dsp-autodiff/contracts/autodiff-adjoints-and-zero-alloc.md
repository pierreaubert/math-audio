# Contract: Differentiable DSP traits, analytical adjoints, and zero-allocation execution

* **Author:** Pierre F. Aubert
* **Date:** 2026-12-31
* **Version:** 1.0
* **Parent spec:** [spec.md](../spec.md)

## 1. Core trait, dual-number, and operator signatures { #signatures }

`math-autodiff` (`lib` crate name `math_audio_autodiff`, version `0.6.1`) exposes frequency-domain Linear Time-Invariant ([LTI](#glossary-lti)) modules, forward-mode dual numbers, time-domain Infinite Impulse Response ([IIR](#glossary-iir)) adjoints, Implicit Function Theorem ([IFT](#glossary-ift)) circuit solvers, Directed Acyclic Graph ([DAG](#glossary-dag)) containers, perceptual losses, and optimizers generic over `T: Scalar` (`f32` and `f64`).

### 1.1 Foundation traits, tensors, contours, and forward-mode dual numbers { #core-traits }

```rust
#[derive(Debug, thiserror::Error)]
pub enum AutodiffError {
    #[error("FFT error: {0}")]
    Fft(#[from] realfft::FftError),
    #[error("{0}")]
    Message(String),
}

pub trait HashBits: Copy {
    fn hash_bits(self) -> u64; // Canonicalizes -0.0 to +0.0 before to_bits()
}

pub trait Scalar:
    num_traits::Float
    + num_traits::NumAssign
    + HashBits
    + std::iter::Sum
    + std::fmt::Display
    + std::fmt::Debug
{}

#[derive(Debug, Clone)]
pub struct DiffTensor<T = f64> {
    pub data: ndarray::ArrayD<num_complex::Complex<T>>,
}

pub trait DiffModule<T> {
    fn forward(&self, input: &DiffTensor<T>) -> Result<DiffTensor<T>, AutodiffError>;
    fn backward(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<DiffTensor<T>, AutodiffError>;

    fn forward_into(&self, input: &DiffTensor<T>, out: &mut DiffTensor<T>) -> Result<(), AutodiffError>;
    fn backward_into(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
        grad_input_out: &mut DiffTensor<T>,
    ) -> Result<(), AutodiffError>;
    fn backward_params_only(
        &mut self,
        input: &DiffTensor<T>,
        output: &DiffTensor<T>,
        grad_output: &DiffTensor<T>,
    ) -> Result<(), AutodiffError>;

    fn input_channels(&self) -> usize;
    fn output_channels(&self) -> usize;
    fn n_bins(&self) -> usize;
    fn parameters(&self) -> Vec<&ndarray::ArrayD<T>>;
    fn parameters_mut(&mut self) -> Vec<&mut ndarray::ArrayD<T>>;
    fn gradients(&self) -> Vec<&ndarray::ArrayD<T>>;
    fn zero_grad(&mut self);
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZContour<T: Scalar = f64> {
    pub nfft: usize,
    pub gamma: T, // 10^(-|alias_decay_db| / (20 * nfft))
}

pub trait TransferModule<T: Scalar> {
    fn input_channels(&self) -> usize;
    fn output_channels(&self) -> usize;
    fn transfer_response(
        &self,
        contour: &ZContour<T>,
    ) -> Result<ndarray::Array3<num_complex::Complex<T>>, AutodiffError>;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dual<T: Scalar, const P: usize> {
    pub val: T,
    pub eps: [T; P],
}
```

### 1.2 Frequency-domain LTI, IIR, time-domain, implicit, graph, loss, and optimizer inventory { #module-inventory }

| Module path | Exported types and functions | Parameter tensor shape | Scalar bound |
| :--- | :--- | :--- | :--- |
| `src/fft.rs`, `src/fft/*.rs` | `Fft<T>`, `Ifft<T>`, `FftAntiAlias<T>`, `IfftAntiAlias<T>`, `FftScalar`, `FftPlans<T>` | None (parameterless) | `T: FftScalar` (`f32`, `f64`) |
| `src/gain.rs` | `Gain<T>`, `ParallelGain<T>`, `Magnitude` | `(n_out, n_in)` / `(n_ch,)` / None | `T: Scalar` |
| `src/delay.rs` | `Delay<T>` (with `with_alias_decay_db`), `ParallelDelay<T>` | `(n_out, n_in)` / `(n_ch,)` | `T: Scalar` |
| `src/matrix.rs` | `Matrix<T>`, `MatrixType::{Dense, Orthogonal}`, `matrix_exp_skew` | `(n_out, n_in)` (square for `Orthogonal`) | `T: Scalar + nalgebra::RealField` |
| `src/recursion.rs` | `Recursion<T>` (`feedforward`, `feedback`) | Delegated to children | `T: Scalar + 'static` |
| `src/iir/biquad.rs` | `Biquad<T>`, `ParallelBiquad<T>` (all 12 `BiquadFilterType` variants) | `(K, P, n_out, n_in)` / `(K, P, n_ch)`, $P \in \{2, 3\}$ | `T: BasisCache` (`f32`, `f64`) |
| `src/iir/sos_filter.rs`, `response.rs` | `SosFilter<T>`, `BasisCache`, `sos_frequency_response[_parallel]` | `(K, 6, n_out, n_in)` (`[b0, b1, b2, a0, a1, a2]`) | `T: BasisCache` |
| `src/iir/svf.rs` | `SvFilter<T>`, `SvfType` (8 modes) | `(1, P, n_out, n_in)`, $P \in \{2, 3\}$ | `T: BasisCache` |
| `src/iir/geq.rs` | `GraphicEq<T>`, `DEFAULT_Q` (`1/sqrt(2)`) | `(n_bands, n_ch)`, $1 \le n_{\text{bands}} \le 10$ | `T: BasisCache` |
| `src/iir/peq.rs` | `ParametricEq<T>`, `PeqBandType`, `peq_{smoothness,sparsity}_penalty[_backward]` | `(K, 3, n_ch)` (`[fc_raw, q_raw, gain_db_raw]`) | `T: BasisCache` |
| `src/param.rs` | `LogFrequency<T>`, `SchurCohnBiquad`, `householder_matrix[_vjp]` | Scalar / `[T; 2]` / `&[T]` | `T: Scalar` |
| `src/time_iir.rs` | `BiquadCoeffs<T>`, `BiquadGrads<T>`, `SosGrads<T>`, `LtvOnePoleGrads<T>`, `biquad_{forward,backward}_tdf2`, `sos_{forward,backward}_tdf2`, `ltv_one_pole_{forward,backward}` | `[T; 3]` (`b`), `[T; 2]` (`a`), `&[T]` (`a[n]`, `b[n]`) | `T: Scalar` |
| `src/implicit.rs` | `implicit_root_1d_vjp`, `implicit_root_nd_vjp`, `DiffDiodeClipperParams`, `DiffDiodeClipperGrads`, `diode_clipper_{forward,backward}` | `&[T]` / 4 physical circuit scalars | `T: Scalar` (VJP), `f64` (diode clipper) |
| `src/system.rs`, `src/graph.rs` | `Series<T>`, `Parallel<T>`, `Shell<T>`, `NodeId`, `Graph<T>` | Aggregated child parameters | `T: Scalar + 'static` |
| `src/loss.rs` | `mse_loss`, `magnitude_mse_loss`, `weighted_mse_loss`, `bark_weighted_loss`, `erb_weighted_loss`, `spectral_convergence_loss`, `log_magnitude_loss`, `multi_scale_spectral_loss` (+ `*_backward`, `bin_frequencies`, `bark_band_index`, `bark_weights`, `erb_weights`) | None | `T: Scalar` |
| `src/optim.rs`, `src/signals.rs` | `Sgd<T>`, `AdamW<T>`, `Lbfgs`, `LbfgsResult`, `GaussNewtonLm`, `flatten_params`, `unflatten_params`, `flatten_gradients`, `SignalType`, `signal_gallery` | `&mut [&mut ArrayD<T>]` / `&[f64]` | `T: Scalar` (`Sgd`, `AdamW`, bridges), `f64` (`Lbfgs`, `GaussNewtonLm`) |

## 2. Analytical adjoint formulas and Wolfram tolerances { #adjoints-and-tolerances }

### 2.1 Exact reverse-mode VJP equations and numerical boundary guards { #adjoint-equations }

1. **Packed real Fast Fourier Transform ([FFT](#glossary-fft)) and Inverse Fast Fourier Transform ([IFFT](#glossary-ifft)) adjoints (`src/fft/`):** Let $M = \lfloor N/2 \rfloor + 1$ and define the packed endpoint predicate $E_N(k) \iff (k = 0) \lor (N \bmod 2 = 0 \land k = N/2)$. Forward `Fft` is unnormalized ($\hat{X}_k = \sum_{t=0}^{N-1} x_t e^{-j 2\pi k t / N}$), and `Ifft` divides by $N$. For real-valued loss $\mathcal{L} = \operatorname{Re}\langle G, Y \rangle$:
   - `Fft::backward` weights upstream spectral gradients by $w_{\text{rfft}}(k) = 1$ if $E_N(k)$ (forcing $\operatorname{Im} \tilde{G}_k = 0$) and $w_{\text{rfft}}(k) = 1/2$ otherwise, then applies unnormalized complex-to-real inverse transform.
   - `Ifft::backward` applies unnormalized real-to-complex forward transform to $\operatorname{Re}(g_t)$ and weights bin $k$ by $w_{\text{irfft}}(k) = 1/N$ if $E_N(k)$ (zeroing imaginary part) and $2/N$ otherwise.
   - `Ifft` and `IfftAntiAlias` call `project_packed_endpoint_residuals` before `realfft` execution, zeroing $\operatorname{Im}(X_k)$ at $E_N(k)$ only when finite and $|\operatorname{Im}(X_k)| \le 4096\,\epsilon_T \max(|\operatorname{Re}(X_k)|, 1)$.
   - `FftAntiAlias` and `IfftAntiAlias` evaluate $w_{\text{fwd}}[t] = \exp(t \ln \gamma)$ and $w_{\text{inv}}[t] = \exp(-t \ln \gamma)$ in `f64` with $\ln \gamma = -|\text{decay}_{\text{dB}}| \ln(10) / (20 N)$ so $O(N)$ multiplicative drift never accumulates in `f32`.
2. **Frequency-domain LTI Vector-Jacobian Product ([VJP](#glossary-vjp)) and contour evaluation:** On the damped circle $z_k^{-1} = \gamma e^{-j 2\pi k / N}$ (with exact $z_0^{-1} = +\gamma + 0j$ at Direct Current ([DC](#glossary-dc)) and $z_{N/2}^{-1} = -\gamma + 0j$ at even Nyquist), a Multiple-Input Multiple-Output ([MIMO](#glossary-mimo)) module $Y_{b,k,o} = \sum_i H_{k,o,i}(\theta) X_{b,k,i}$ accumulates real parameter gradients and complex Wirtinger input gradients:
   $$\frac{\partial \mathcal{L}}{\partial \theta_p} \mathrel{+}= \operatorname{Re}\sum_{b,k,o,i} \left(G_{b,k,o} X_{b,k,i}^*\right) \left(\frac{\partial H_{k,o,i}}{\partial \theta_p}\right)^*, \qquad (\nabla_X \mathcal{L})_{b,k,i} = \sum_o H_{k,o,i}^* G_{b,k,o}.$$
3. **Closed-loop MIMO feedback recursion (`src/recursion.rs`):** With $A_k = (I - H_{\text{fb},k})^{-1}$ and $H_{\text{closed},k} = A_k H_{\text{ff},k}$, letting $\Delta_k = \sum_b G_{b,k} X_{b,k}^H$:
   $$\nabla_{H_{\text{ff},k}} \mathcal{L} = A_k^H \Delta_k, \qquad \nabla_{H_{\text{fb},k}} \mathcal{L} = (A_k^H \Delta_k) H_{\text{ff},k}^H A_k^H.$$
4. **Second-Order Section ([SOS](#glossary-sos)) cascade VJP and forward-mode dual filter designers (`src/iir/`):**
   - Each section $s$ evaluates $B_{s,k} = b_{s,0}\gamma^0 + b_{s,1}\gamma z_k^{-1} + b_{s,2}\gamma^2 z_k^{-2}$ and $A_{s,k} = a_{s,0}\gamma^0 + a_{s,1}\gamma z_k^{-1} + a_{s,2}\gamma^2 z_k^{-2}$, accumulating $H_k = \prod_{s=0}^{K-1} \operatorname{cdiv}(B_{s,k}, A_{s,k})$ via max-component-scaled `complex_div`.
   - When all $B_{s,k}$ exceed $\sqrt{T_{\min}}$ and $H_k$ is finite and non-zero, the fast VJP computes $c_{b,s,k} = \Delta_k^* \operatorname{cdiv}(H_k, B_{s,k})$ and $c_{a,s,k} = -\Delta_k^* \operatorname{cdiv}(H_k, A_{s,k})$ in $O(M K)$. When any section numerator vanishes or falls below $\sqrt{T_{\min}}$ (such as a notch zero at Nyquist or subnormal tap), `sos_coefficient_vjp_with_basis` switches that `(out_ch, in_ch)` pair to an exact $O(M K)$ prefix-suffix product $\prod_{r \ne s} (B_{r,k}/A_{r,k})$, and skips all-zero off-diagonal MIMO pairs in $O(1)$ whenever $K \ge 2$.
   - Physical-to-tap Jacobians $\partial(b, a)/\partial\theta$ in `Biquad` (9 Q/shelf/matched variants), `SvFilter` (all 8 Topology-Preserving Transform ([TPT](#glossary-tpt)) State-Variable Filter ([SVF](#glossary-svf)) modes), `GraphicEq`, and `ParametricEq` run once in `Dual<f64, P>` forward-mode arithmetic. `ParametricEq` clamps cutoffs to $[m, f_s/2 - m]$ with $m = \frac{f_s}{2}\min(\epsilon_T^{1/3}, 1.5 \times 10^{-3})$, and `SvFilter` clamps $f_c \in [\max(1, 1.5 f_s \sqrt{\epsilon_T}), 0.499 f_s]$ and $R \ge \max(10^{-6}, \sqrt{\epsilon_T})$.
5. **Orthogonal parameterizations, time-domain recurrences, and implicit nonlinear roots:**
   - `MatrixType::Orthogonal` forms $M = \exp(R - R^T)$ and computes $\nabla_R \mathcal{L} = U - U^T$ where $U$ is the upper-right $n \times n$ block of $\exp\!\begin{pmatrix} S^T & \nabla_M \mathcal{L} \\ 0 & S^T \end{pmatrix}$ with $S = R - R^T$.
   - `householder_matrix` and `householder_matrix_vjp` normalize $u = v / \|v\|_\infty$ so $\|u\|_2^2 \in [1, n]$ never overflows or underflows `f32`/`f64`.
   - `biquad_backward_tdf2` propagates adjoint states backward for $i = N-1 \dots 0$: $\bar{y}_i = g_{y,i} - a_1 \lambda_1 - a_2 \lambda_2$, $g_{x,i} = b_0 \bar{y}_i + b_1 \lambda_1 + b_2 \lambda_2$, $\nabla_b \mathrel{+}= [\bar{y}_i, \lambda_1, \lambda_2] x_i$, $\nabla_a \mathrel{-}= [\lambda_1, \lambda_2] y_i$, $(\lambda_1, \lambda_2) \leftarrow (\bar{y}_i, \lambda_1)$.
   - `diode_clipper_forward` solves $F(v_n) = (g_r + g_c)v_n + 2 I_s \sinh(v_n / (\eta V_t)) - g_r u_n - s_{n-1} = 0$ via safeguarded 64-step Newton-bisection on $[0, \min(|r|/g_{\text{lin}}, \eta V_t \operatorname{asinh}(|r|/(2 I_s)))]$ (or exact linear division when $I_s = 0$), and `diode_clipper_backward` applies 1-D IFT $\lambda_n = (g_{v,n} + 2 g_c g_{s,n}) / (\partial F / \partial v_n)$ with $g_{s,n-1} = \lambda_n - g_{s,n}$.

### 2.2 Wolfram Engine golden validation suite (`crates/math-qa`) { #wolfram-goldens }

| Case ID (`validation-manifest.toml`) | Integration test | Verified invariant | Registered tolerance |
| :--- | :--- | :--- | :--- |
| `math-qa.autodiff-gradients.v1` | `wolfram_autodiff_gradients` | Symbolic Transposed Direct-Form II ([TDF-II](#glossary-tdf2)) biquad and damped `Delay` VJP | `1e-11` (abs) |
| `math-qa.autodiff-bandpass.v1` | `wolfram_autodiff_bandpass` | Robert Bristow-Johnson ([RBJ](#glossary-rbj)) geometric-center bandpass response | `1e-9` (rel) |
| `math-qa.ad-biquad-variants.v1` | `wolfram_ad_biquad_variants` | `Biquad` and `ParallelBiquad` response and VJP across Peak, Shelf, Notch, AllPass | `1e-9` (rel) |
| `math-qa.ad-biquad-f32-dc-cache.v1` | `wolfram_ad_biquad_f32_dc_cache` | `f32` 5 Hz @ 192 kHz DC cancellation fix and `filter_type` cache invalidation | `1e-4` (`f32`), `1e-10` (`f64`) |
| `math-qa.ad-peq-nonfinite.v1` | `wolfram_ad_peq_nonfinite` | Parametric Equalizer ([PEQ](#glossary-peq)) response, priors, and `NaN`/`Inf` rejection | `1e-9` (rel) |
| `math-qa.ad-peq-endpoint-margin.v1` | `wolfram_ad_peq_endpoint_margin` | `f64` and `f32` PEQ DC/Nyquist transfer limits at `fc_raw` $\in \{\pm 20, \pm 40\}$ | `3e-5` (`f64`), `0.06` (`f32`) |
| `math-qa.ad-svf-f32-stability.v1` | `wolfram_ad_svf_f32_stability` | `SvFilter<f32>` across all 8 modes at DC clamp, high-Q Nyquist, and interior resonance | `1e-4` (interior), `0.05` (endpoints) |
| `math-qa.ad-sos-pole-scaling.v1` | `wolfram_ad_sos_pole_scaling` | `SosFilter<f32>` pole validation and VJP under $10^{20}$ tap scaling | `1e-4` (rel) |
| `math-qa.ad-sos-vjp-scaling.v1` | `wolfram_ad_sos_vjp_scaling` | $K=10$ $10^5$-scaled cascade, $10^{-39}$ subnormal numerator VJP, $10^{20}$ Jacobian | `1e-4` (rel) |
| `math-qa.ad-fft-ifft-endpoints.v1` | `wolfram_ad_fft_ifft_endpoints` | `f32`/`f64` endpoint residual projection at $10^6$ scale and $N=4096$ `f32` envelopes | `1e-5` (rel) |
| `math-qa.ad-recursion-2x2-scale.v1` | `wolfram_ad_recursion_2x2_scale` | $2 \times 2$ closed-loop feedback with $I - H_{\text{fb}} \approx 10^{-10} I$ ($\kappa \approx 1$) | `1e-5` (rel) |
| `math-qa.ad-recursion-wide-rect.v1` | `wolfram_ad_recursion_wide_rect` | Wide rectangular `Recursion` ($n_{\text{in}}=1, n_{\text{out}}=17 > 16$) buffered VJP | `1e-10` (abs) |
| `math-qa.ad-householder-scale.v1` | `wolfram_ad_householder_scale` | `householder_matrix[_vjp]` across $10^{-12}$ to $10^{20}$ (`f32`) and $10^{155}$ (`f64`) | `1e-5` (`f32`), `1e-12` (`f64`) |
| `math-qa.ad-implicit-diode-edge.v1` | `wolfram_ad_implicit_diode_edge` | Violent $\pm 20\text{ kV}$ transient diode IFT VJP, $I_s=0$ linear limit, singular guard | `1e-9` (rel) |
| `math-qa.ad-loss-edge-scales.v1` | `wolfram_ad_loss_edge_scales` | `f32` spectral convergence ($10^{-25}, 10^{20}$), asymmetric MSE, 0-D multi-scale, $2\cdot 10^{38}$ weights | `1e-5` (rel) |
| `math-qa.ad-adamw-beta-edge.v1` | `wolfram_ad_adamw_beta_edge` | `AdamW` boundary steps at $\beta_1=1$, $\beta_2=1$, and $\epsilon=0$ with zero gradient | `1e-12` (rel) |
| `math-qa.ad-optim-scales.v1` | `wolfram_ad_optim_scales` | `AdamW<f32>` $10^{20}$ norm clip, `Lbfgs` $10^{-12}$ scale, `GaussNewtonLm` $10^{-10}$ scale | `1e-5` (rel) |

## 3. Complexity, memory, and benchmark contract { #complexity-and-memory }

Let $B$ be batch size, $N$ transform size, $M = \lfloor N/2 \rfloor + 1$ frequency bins, $C_{\text{in}}$ and $C_{\text{out}}$ channel counts, and $K$ cascaded filter sections.

| Operator family | Forward time | Backward time | Current `_into` heap allocations | Target steady-state `_into` allocations |
| :--- | :--- | :--- | :--- | :--- |
| `Fft`, `Ifft`, `FftAntiAlias`, `IfftAntiAlias` | $O(B C N \log N)$ | $O(B C N \log N)$ | 2–3 per call (`ArrayD` + `output_shape_for` Vec, default `*_into`) | `0` (reuse `out` + thread-local `FftBuffers` + struct `Arc<FftPlans>`) |
| `Gain`, `Delay` | $O(B M C_{\text{out}} C_{\text{in}})$ | $O(B M C_{\text{out}} C_{\text{in}})$ | 1 small `Vec<usize>` (`input_shape.to_vec()`) in `forward_into` | `0` (stack shape check before `reset_buffer`) |
| `ParallelGain`, `Magnitude`, `ParallelDelay`, `Matrix` | $O(B M C)$ or $O(B M C_{\text{out}} C_{\text{in}} + C^3)$ | Same | Full `ArrayD` output/grad + `DMatrix` temporaries (default `*_into`) | `0` (`reset_buffer` + preallocated `DMatrix` scratch on `Matrix`) |
| `Biquad`, `ParallelBiquad`, `SosFilter` | $O(M C_{\text{out}} C_{\text{in}}(K + B))$ | $O(M C_{\text{out}} C_{\text{in}}(K + B))$ | Full `ArrayD` + 5 VJP `Vec`/`Array4` + `work_grad_input` `mem::replace` | `0` (write directly to `grad_input_out`, preallocate VJP workspace) |
| `GraphicEq`, `ParametricEq`, `SvFilter` | $O(M C^2 (K + B))$ (dense inner `SosFilter`) | $O(M C^2 (K + B))$ | Allocates fresh `SosFilter` on every `forward` + VJP temporaries | `0` (diagonal $O(M C (K + B))$ response/VJP for GEQ/PEQ, reusable buffer) |
| `Recursion` ($1 \times 1$, $2 \times 2$ vs $C \ge 3$) | $O(M(B C_{\text{out}} C_{\text{in}} + 1))$ vs $+ O(M C_{\text{out}}^3)$ | $O(M(B C_{\text{out}} C_{\text{in}} + C_{\text{out}}^2(C_{\text{in}} + C_{\text{out}})))$ | Full `ArrayD` + `grad_input` `mem::replace` eviction on every `backward` | `0` when cache warm (direct `grad_input_out` write + `TransferModule`) |
| `Series`, `Parallel`, `Shell`, `Graph` | Sum of child forwards | Sum of trainable child backwards | Clones intermediate `DiffTensor`s and `Vec<Option<DiffTensor>>` per step | `0` (preallocated arena slots driven via child `forward_into`/`backward_into`) |
| `time_iir` (TDF-II / LTV Blelloch scan) | $O(N K)$ / $O(N)$ work ($O(\log N)$ depth) | $O(N K)$ / $O(N)$ work | Allocates `Vec<T>` outputs and `resize(next_power_of_two)` scan buffer | `0` via `*_into` slice kernels ($O(N)$ sequential single-thread fast path) |
| `implicit::diode_clipper_*` | $O(N \cdot I_{\text{Newton}})$, $I_{\text{Newton}} \le 64$ | $O(N)$ (1 division/sample) | Allocates `(Vec<f64>, Vec<f64>)` and `Vec<f64>` per call | `0` via `diode_clipper_{forward,backward}_into` caller slices |

Criterion benchmark target `crates/math-autodiff/benches/biquad_bench.rs` (invoked by `just qa-autodiff` with `--quick` and `just bench-math` in full) measures 15 benchmark groups at `NFFT = 8192` (`fft`, `biquad`, `gain`, `delay`, `into_api`, `series`, `mse_loss`, `magnitude_mse_loss` forward and backward) and `NFFT = 1024` (`recursion` $2 \times 2$ forward and backward).

## 4. Discovered correctness and performance gaps { #discovered-gaps }

| Gap ID | File and lines | Symbol(s) | Violated rule or contract | Concrete defect | Required remediation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `GAP-006-01` | `src/iir/biquad.rs:220-242`, `src/iir/biquad/compute.rs:25-54,138-163`, `parallel_biquad.rs:127-149` | `Biquad`, `ParallelBiquad`, `compute_lowpass_highpass[_coeffs]`, `compute_bandpass[_coeffs]` | Rule `MA-1` | `validate_scalars` checks `fs` and `alias_decay_db` without checking `self.param` finiteness; `NaN` or `+/-Inf` linear gain in `Lowpass`, `Highpass`, or `Bandpass` poisons outputs and `param_grad` with `NaN`. | Reject non-finite `self.param` elements with `Err(AutodiffError::Message)` in `Biquad` and `ParallelBiquad` forward and backward before mutating `param_grad`. |
| `GAP-006-02` | `src/param.rs:32-55,70-91`, `src/delay.rs:288-291,534-729`, `src/implicit.rs:26-45,170-323` | `LogFrequency`, `SchurCohnBiquad`, `Delay::with_alias_decay_db`, `ParallelDelay`, `implicit_root_1d_vjp`, `diode_clipper_*` | Rule `MA-1` | `LogFrequency::new` accepts `f_max = Inf` (`Inf > f_min`); `LogFrequency` and `SchurCohnBiquad` propagate `NaN`; `Delay::with_alias_decay_db` accepts `NaN`/`Inf`; `ParallelDelay` lacks `alias_decay_db`; `implicit_root_1d_vjp` overflows on subnormal `df_dv`; `diode_clipper_*` fails to validate `r_ohm > 0`, `eta_vt > 0`, `sample_rate > 0`, `c_farad >= 0`, `i_sat >= 0`, and finite inputs. | Enforce finiteness and domain checks (`try_new` + fallible/guarded evaluation), add `ParallelDelay::with_alias_decay_db`, and guard `|df_dv| <= 1e-18` and `!lambda.is_finite()` in `implicit_root_1d_vjp`. |
| `GAP-006-03` | `src/iir/biquad.rs:347-427` | `Biquad::forward` | Principle 2 numerical stability | Multiplies all $K$ section numerators into `num_slice` and all $K$ denominators into `den_slice` before one unscaled complex `/`, risking overflow/underflow on deep cascades where `backward` uses per-section `complex_div`. | Accumulate `h_slice[acc_idx] *= complex_div(numerator, denominator)` per section (matching `response.rs` and `ParallelBiquad::forward`). |
| `GAP-006-04` | `src/recursion.rs:73-160` | `invert_complex_matrix` | Principle 4 solver stability | `1x1` branch uses scale-dependent `norm_sqr() <= 1e-30` (vs scale-relative `2x2`), and `n >= 3` calls `DMatrix::try_inverse()` which passes near-singular matrices ($\kappa > 10^{12}$), causing $O(\kappa^2)$ gradient explosion in `Recursion::backward`. | Apply consistent scale-relative singularity/conditioning checks across $1 \times 1$, $2 \times 2$, and $N \ge 3$ (e.g. SVD or LU reciprocal-condition bound). |
| `GAP-006-05` | `src/time_iir.rs:242-380` | `affine_prefix_scan_in_place`, `ltv_one_pole_{forward,backward}` | Principle 2 & zero-alloc | Blelloch scan runs sequentially on 1 CPU thread, reallocates `elems` to `next_power_of_two()` ($4\times$–$8\times$ arithmetic overhead vs sequential loop), and overflows cumulative `a` products on long blocks when $|a[n]| > 1$, yielding `0.0 * Inf = NaN` in down-sweep. | Validate input finiteness, provide zero-alloc sequential $O(N)$ `ltv_one_pole_{forward,backward}_into` default on single thread, and guard non-finite product growth in associative scan. |
| `GAP-006-06` | `src/iir/biquad.rs:510,636`, `src/iir/sos_filter.rs:324,444`, `src/recursion.rs:636,820` | `Biquad::backward`, `SosFilter::backward`, `Recursion::backward` | Zero-alloc (`T0-3` / `FR-012`) | `std::mem::replace(&mut self.work_grad_input, ArrayD::zeros(IxDyn(&[])))` steals the cached buffer on every `backward` call, forcing full `(B, M, C)` reallocation on every step. | Implement `backward_into` writing directly into caller `grad_input_out` via `reset_buffer`, and implement `backward_params_only` skipping `grad_input` completely. |
| `GAP-006-07` | `src/module.rs:165-217`, `src/gain.rs:163`, `src/delay.rs:333`, 14 `DiffModule` impls | `DiffModule::{forward_into, backward_into, backward_params_only}` | Zero-alloc (`FR-012`) | 14 of 16 `DiffModule` types inherit allocating defaults; `Gain::forward_into` and `Delay::forward_into` allocate `input_shape.to_vec()` on every call; `Shell` does not implement `DiffModule<T>`. | Override `forward_into`, `backward_into`, and `backward_params_only` across all `DiffModule` types (including `Shell`), checking shapes in place without `to_vec()`. |
| `GAP-006-08` | `src/iir/geq.rs:264,322`, `src/iir/peq.rs:561,600`, `src/iir/svf.rs:464`, `src/iir/response.rs:306-307,507-509` | `GraphicEq::forward`, `ParametricEq::forward`, `SvFilter::forward`, `sos_coefficient_vjp_with_basis` | Zero-alloc & $O(C)$ scaling | `GEQ`, `PEQ`, and `SVF` allocate a fresh dense `(K, 6, C, C)` `SosFilter` on every `forward` ($O(C^2)$ off-diagonal waste for diagonal EQs), and `sos_coefficient_vjp_with_basis` allocates 5 heap buffers per `backward`. | Evaluate diagonal 3-D SOS responses directly for `GEQ`/`PEQ`, reuse internal caches via `RefCell` or caller buffers, and pass preallocated VJP workspace into `sos_coefficient_vjp_with_basis`. |
| `GAP-006-09` | `src/transfer.rs:94-107`, `src/recursion.rs:25-56,486-487`, `src/fft/fft_scalar.rs:38-47,84-93`, `src/graph.rs:94-206` | `TransferModule`, `Recursion`, `FftScalar::shared_plans`, `Graph` | Architecture & zero-alloc | `TransferModule` has 0 implementations (`Recursion` fabricates `(C, M, C)` identity batches); `Fft`/`Ifft` lock global `FFT_PLAN_CACHE_*` `Mutex` every call; `Graph` clears/clones all `DiffTensor` activations and `Vec<Option<DiffTensor>>` per step. | Implement `TransferModule` on LTI leaf modules, store `Arc<FftPlans<T>>` on FFT structs at construction, and preallocate reusable activation/cotangent arenas on `Graph<T>`. |
| `GAP-006-10` | `src/fft/misc.rs:98-144`, `src/fft/fft_scalar.rs:114-144` | `copy_real_parts_neon`, `store_real_as_complex_neon` | Rule `MA-3` | `aarch64` NEON `unsafe` kernels compile out the scalar loop via `#[cfg(not(...))]`, preventing deterministic scalar-vs-NEON parity tests across odd/unaligned lengths; `f32` and `x86_64` lack vectorized equivalents. | Retain an unconditional `pub(crate)` scalar reference function and add deterministic `MA-3` parity tests across aligned, odd, and prime lengths. |
| `GAP-006-11` | `src/graph.rs:277-319`, `tests/f32_tests.rs` | `Graph<T>`, `f32` backward operators | Rule `MA-4` | `Graph<T>` has only one manual `1x1` linear `Gain` test and zero central finite-difference Jacobian or `skip_non_trainable`/`f32` tests; `MatrixType::Orthogonal`, `ParallelGain`, `ParallelDelay`, `Magnitude`, `time_iir`, and perceptual/multi-scale losses lack `f32` FD Jacobian tests. | Add comprehensive `f64` and `f32` central finite-difference Jacobian tests for multi-branch `Graph<T>` topologies and all missing `f32` backward operators. |
| `GAP-006-12` | `guardrails/panic-baseline.json`, `src/fft/misc.rs:7-10`, `src/gain.rs:683`, `src/time_iir.rs`, `examples/*.rs`, `benches/*.rs` | Fallible constructors, slice adjoints, examples, benches | Panic ratchet (`107` unwrap, `49` expect, `1871` indexing) | Public constructors (`Fft`, `Ifft`, `Magnitude`, `LogFrequency`, `Dual::variable`, `signal_gallery`) and slice adjoints panic via `assert!`, while `--all-targets` clippy counts `unwrap`/`expect` across `src`, `examples`, and `benches`. | Add `try_*` `Result`-returning constructors/adjoints, replace internal `.expect(...)` with checked slices/errors, and eliminate `unwrap`/`expect` in `examples/` and `benches/`. |

---

## Annex A: Panic-ratchet and coverage baseline inventory { #annex-a-ratchets }

* **Coverage ratchet (`Justfile`):** `qa_cov_autodiff := "76"` enforced via `CARGO_PROFILE_RELEASE_OPT_LEVEL=0 cargo llvm-cov -p math-autodiff --summary-only --release --fail-under-lines 76 --ignore-filename-regex 'rustlib/src/rust|registry/src'`.
* **Checked-in panic ratchet (`guardrails/panic-baseline.json`, verified by `scripts/guardrails/panic_ratchet.py` across `--all-targets` with `clippy.toml` test exemptions):**
  - `unwrap_used`: `107` (`2` in `src/` test/doctest blocks, `105` in `examples/` and `benches/biquad_bench.rs`).
  - `expect_used`: `49` (`12` in non-test `src/` paths including `module.rs:36,42`, `delay.rs:167`, `fft.rs:144,232`, `fft/ifft.rs:112`, `iir/biquad.rs:264,349,352,355`, `iir/biquad/parallel_biquad.rs:183`, `recursion.rs:567,784`, `time_iir.rs:158`, plus `examples/`).
  - `indexing_slicing`: `1871`.

## Annex B: Glossary and acronyms { #annex-b-glossary }

| Term | Expansion and definition | Introduced in |
| :--- | :--- | :--- |
| <a id="glossary-dag"></a>**DAG** | Directed Acyclic Graph. Arena-indexed Wengert computation graph (`Graph<T>`) supporting multi-consumer branches and skip connections. | [Section 1](#signatures) |
| <a id="glossary-dc"></a>**DC** | Direct Current. Zero-frequency bin ($k = 0$) of a real FFT spectrum. | [Section 2.1](#adjoint-equations) |
| <a id="glossary-fft"></a>**FFT** | Fast Fourier Transform. Real-to-complex discrete Fourier transform (`Fft`, `FftAntiAlias`). | [Section 2.1](#adjoint-equations) |
| <a id="glossary-ifft"></a>**IFFT** | Inverse Fast Fourier Transform. Complex-to-real inverse discrete Fourier transform (`Ifft`, `IfftAntiAlias`). | [Section 2.1](#adjoint-equations) |
| <a id="glossary-ift"></a>**IFT** | Implicit Function Theorem. Exact root differentiation solving $(\partial F/\partial v)^T \lambda = g_v$ at $F(v^*, \theta) = 0$. | [Section 1](#signatures) |
| <a id="glossary-iir"></a>**IIR** | Infinite Impulse Response. Recursive rational filter family (`Biquad`, `SosFilter`, `SvFilter`, `GraphicEq`, `ParametricEq`, `time_iir`). | [Section 1](#signatures) |
| <a id="glossary-lti"></a>**LTI** | Linear Time-Invariant. Frequency-domain transfer-function operator class evaluated on `ZContour<T>`. | [Section 1](#signatures) |
| <a id="glossary-mimo"></a>**MIMO** | Multiple-Input Multiple-Output. Multi-channel transfer matrix coupling `n_in` inputs to `n_out` outputs. | [Section 2.1](#adjoint-equations) |
| <a id="glossary-peq"></a>**PEQ** | Parametric Equalizer. Multi-section peaking/shelving cascade (`ParametricEq<T>`). | [Section 2.2](#wolfram-goldens) |
| <a id="glossary-rbj"></a>**RBJ** | Robert Bristow-Johnson. Audio EQ Cookbook bilinear biquad coefficient formulas. | [Section 2.2](#wolfram-goldens) |
| <a id="glossary-sos"></a>**SOS** | Second-Order Section. Three-pole, three-zero biquadratic rational filter stage. | [Section 2.1](#adjoint-equations) |
| <a id="glossary-svf"></a>**SVF** | State-Variable Filter. Zero-delay feedback state-variable filter (`SvFilter<T>`). | [Section 2.1](#adjoint-equations) |
| <a id="glossary-tdf2"></a>**TDF-II** | Transposed Direct-Form II. Canonical two-state time-domain biquad recurrence (`biquad_forward_tdf2`). | [Section 2.2](#wolfram-goldens) |
| <a id="glossary-tpt"></a>**TPT** | Topology-Preserving Transform. Zavalishin trapezoidal integrator discretization. | [Section 2.1](#adjoint-equations) |
| <a id="glossary-vjp"></a>**VJP** | Vector-Jacobian Product. Reverse-mode cotangent pullback contracting upstream loss gradients with local analytical Jacobians. | [Section 2.1](#adjoint-equations) |
