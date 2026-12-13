(* math-qa case math-qa.dsp-dynamics-time-constants.v1.
   One-pole dynamics time constants:
   - alpha = Exp[-1/(tau_ms * 0.001 * fs)] for tau_ms > 0 and fs > 0; 0 otherwise.
   - Step response from 0 to target after N samples: target * (1 - alpha^N).
   - MeasuredMakeup linear gain: 10^(avg_gr_db / 20).
   - DualRelease sustain blend between fast and slow release coefficients. *)

Off[General::munfl];
alpha[tauMs_, fs_] := If[tauMs <= 0. || fs <= 0., 0., Exp[-1./(tauMs*0.001*fs)]];
stepResponse[target_, tauMs_, fs_, n_] := Module[{a = alpha[tauMs, fs]},
  target * (1. - a^n)
];

a48 = alpha[10., 48000.];
a96 = alpha[10., 96000.];
a192 = alpha[10., 192000.];

step48 = stepResponse[6., 10., 48000., 480];
step96 = stepResponse[6., 10., 96000., 960];
step192 = stepResponse[6., 10., 192000., 1920];
stepZeroTau = stepResponse[6., 0., 48000., 1];
stepNegFs = stepResponse[6., 10., -48000., 480];
makeupLinear6 = 10.^(6./20.);

fastCoeff = alpha[50., 48000.];
slowCoeff = alpha[200., 48000.];
sustainCoeff = alpha[200., 48000.];
(* First sample gr=10 has delta=10 > 0.01 -> sustained=0; remaining 47999 samples have delta=0 -> sustained=1 *)
sustain48k = 1. - sustainCoeff^47999;
dual48kCoeff = fastCoeff * (1. - sustain48k) + slowCoeff * sustain48k;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-dynamics-time-constants.v1",
  "alpha_10ms_48k" -> N[a48, 16],
  "alpha_10ms_96k" -> N[a96, 16],
  "alpha_10ms_192k" -> N[a192, 16],
  "step_6db_10ms_48k_480" -> N[step48, 16],
  "step_6db_10ms_96k_960" -> N[step96, 16],
  "step_6db_10ms_192k_1920" -> N[step192, 16],
  "step_6db_0ms_48k_1" -> N[stepZeroTau, 16],
  "step_6db_10ms_neg_fs" -> N[stepNegFs, 16],
  "makeup_linear_6db" -> N[makeupLinear6, 16],
  "dual_release_transient_coeff" -> N[fastCoeff, 16],
  "dual_release_sustained_48k_coeff" -> N[dual48kCoeff, 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
