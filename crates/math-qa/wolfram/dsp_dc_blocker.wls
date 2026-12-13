(* math-qa case math-qa.dsp-dc-blocker.v1.
   First-order DC blocker H(z) = (1 - z^-1)/(1 - R*z^-1):
   - R = Clip[1 - 2*Pi*fc/fs, {0.9, 0.99999}] for finite positive fs, fc.
   - Unit DC step response: y[n] = R^n for n >= 0.
   - Steady-state Nyquist gain magnitude: |H(-1)| = 2 / (1 + R). *)

Off[General::munfl];
calcR[fc_, fs_] := If[fs <= 0. || fc <= 0., 0.99999, Clip[1. - 2.*Pi*fc/fs, {0.9, 0.99999}]];

r48k5 = calcR[5., 48000.];
r8k50 = calcR[50., 8000.];
rFallback = 0.99999;

dcStepIndices = {0, 1, 100, 4800};
dcStep48k5 = N[r48k5^#, 16] & /@ dcStepIndices;
nyqGain48k5 = N[2./(1. + r48k5), 16];
nyqGain8k50 = N[2./(1. + r8k50), 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-dc-blocker.v1",
  "r_48k_5hz" -> N[r48k5, 16],
  "r_8k_50hz" -> N[r8k50, 16],
  "r_fallback" -> N[rFallback, 16],
  "dc_step_indices" -> dcStepIndices,
  "dc_step_48k_5hz" -> dcStep48k5,
  "nyquist_gain_48k_5hz" -> nyqGain48k5,
  "nyquist_gain_8k_50hz" -> nyqGain8k50
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
