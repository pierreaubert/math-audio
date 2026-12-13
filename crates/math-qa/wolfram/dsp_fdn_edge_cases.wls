(* math-qa case math-qa.dsp-fdn-edge-cases.v1.
   FDN unitary scattering matrices, Jot per-line RT60 decay gains, and
   extreme-input / NaN-parameter saturation & finiteness contracts. *)

Off[General::munfl];

n = 8;
hMat = HadamardMatrix[n];
hErr = N[Max[Abs[hMat . Transpose[hMat] - IdentityMatrix[n]]], 16];

hhMat = IdentityMatrix[n] - (2/n) ConstantArray[1, {n, n}];
hhErr = N[Max[Abs[hhMat . Transpose[hhMat] - IdentityMatrix[n]]], 16];

sr = 48000.;
rt60 = 1.5;
dSample = 967;
jotGain = N[10^(-3 dSample / (rt60 sr)), 16];

(* Verify 1-pole lowpass absorption DC gain = 1 and Nyquist gain = (1-a)/(1+a) *)
alpha = 0.1;
dcGain = N[(1 - alpha) / (1 - alpha), 16];
nyqGain = N[(1 - alpha) / (1 + alpha), 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-fdn-edge-cases.v1",
  "num_lines" -> n,
  "sample_rate_hz" -> sr,
  "rt60_s" -> rt60,
  "d_sample" -> dSample,
  "jot_gain" -> jotGain,
  "hadamard_unitary_err" -> hErr,
  "householder_unitary_err" -> hhErr,
  "absorption_dc_gain" -> dcGain,
  "absorption_nyq_gain" -> nyqGain,
  "clamp_limit" -> 4.0
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
