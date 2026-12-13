(* Oracle: Scale-invariant analytic cross-correlation sweep lag across
   denormal (1e-30), tiny (1e-20), unity (1.0), and huge (1e20) scales.
   Exact Farina log sweep f0=100 Hz -> f1=8000 Hz, T=0.05 s at fs=48000 Hz,
   delayed by D = 37 samples. *)

fs = 48000;
f0 = 100.0;
f1 = 8000.0;
dur = 0.05;
delay = 37;
n = Round[fs * dur];

refUnit = Table[
  With[{t = (i - 1)/fs},
    Sin[2 Pi f0 dur / Log[f1/f0] * (Exp[(t/dur) * Log[f1/f0]] - 1)]
  ],
  {i, 1, n}
];

(* Verify exact cross-correlation peak lag in Wolfram using Fourier *)
verifyLag[ref_, rec_] := Module[{m, xr, yr, x, y, c, env, peakIdx},
  m = 2^Ceiling[Log[2, Length[ref] + Length[rec] - 1]];
  xr = PadRight[ref, m];
  yr = PadRight[rec, m];
  x = Fourier[xr, FourierParameters -> {1, -1}];
  y = Fourier[yr, FourierParameters -> {1, -1}];
  c = ConstantArray[0.0 + 0.0 I, m];
  Do[c[[k]] = 2 * Conjugate[x[[k]]] * y[[k]], {k, 2, m/2}];
  env = Abs[InverseFourier[c, FourierParameters -> {1, -1}]];
  peakIdx = Ordering[Take[env, Length[rec]], -1][[1]] - 1;
  peakIdx
];

recUnit = Join[ConstantArray[0.0, delay], refUnit, ConstantArray[0.0, 256]];
verifiedDelay = verifyLag[refUnit, recUnit];

cases = Map[
  Function[entry,
    <|
      "id" -> entry[[1]],
      "ref_scale" -> N[entry[[2]], 16],
      "rec_scale" -> N[entry[[3]], 16],
      "expected_lag" -> verifiedDelay,
      "expected_normalized_peak" -> 1.0
    |>
  ],
  {
    {"unity", 1.0, 0.5},
    {"tiny_1e_20", 10^-20, 10^-20},
    {"denormal_1e_30", 10^-30, 10^-30},
    {"huge_1e20", 10^20, 10^20},
    {"asymmetric_1_to_1e_30", 1.0, 10^-30}
  }
];

out = <|
  "case" -> "math-qa.dsp-sweep-lag-scale.v1",
  "sample_rate" -> fs,
  "f0" -> f0,
  "f1" -> f1,
  "duration" -> dur,
  "delay" -> delay,
  "cases" -> cases
|>;
Print[ExportString[out, "RawJSON", "Compact" -> True]];
