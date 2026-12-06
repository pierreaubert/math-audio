(* math-qa case math-qa.adaa2-tent-kernel.v1.
   Independent Wolfram oracle for 2nd-order antiderivative antialiasing (ADAA2):
   1. Exact symbolic antiderivatives F1(x) = Log[Cosh[x]] and
      F2(x) = Integral[F1(u), {u, 0, x}] for tanh(x), cross-checked against
      math-analog::hermite_lut::HermiteAdaaTable.
   2. Direct numerical integration (NIntegrate) of the continuous-time tent
      kernel convolution:
        y[n] = Integral[t * tanh(x[n-2] + t (x[n-1] - x[n-2])), {t, 0, 1}]
             + Integral[(1 - t) * tanh(x[n-1] + t (x[n] - x[n-1])), {t, 0, 1}]
      across a linear ramp, a non-monotonic sine crest (where x[n] ~ x[n-2]),
      and a quiet sub-1e-4 zero-crossing sequence, cross-checked against
      math-dsp::adaa::adaa2_tanh. *)

Off[General::munfl];

f1Tanh[x_] := Log[Cosh[x]];
f2Tanh[x_] := If[x == 0, 0.,
  Sign[x] * (0.5 * (Abs[x]^2 + PolyLog[2, -Exp[-2 Abs[x]]]) - Log[2] Abs[x] + Pi^2 / 24)
];

tentOut[xm2_, xm1_, x0_] := Module[{tail, lead},
  tail = NIntegrate[t * Tanh[xm2 + t * (xm1 - xm2)], {t, 0, 1}, WorkingPrecision -> 24];
  lead = NIntegrate[(1 - t) * Tanh[xm1 + t * (x0 - xm1)], {t, 0, 1}, WorkingPrecision -> 24];
  N[tail + lead, 16]
];

runSeq[seq_] := Module[{ext = Join[{0, 0}, SetPrecision[seq, 30]], n = Length[seq]},
  Table[tentOut[ext[[k]], ext[[k + 1]], ext[[k + 2]]], {k, 1, n}]
];

gridPts = {-3.5, -1.2, -0.1, 0.0, 0.5, 2.0, 5.0};
rampSeq = {0.0, 0.4, 0.8, 1.2, 1.6, 2.0};
sineSeq = Table[N[1.8 * Sin[2 * Pi * 0.17 * k], 16], {k, 0, 11}];
quietSeq = {0.0, 0.00003, -0.00002, 0.00004, 0.0};

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.adaa2-tent-kernel.v1",
  "grid_points" -> gridPts,
  "tanh_f" -> Table[N[Tanh[SetPrecision[x, 30]], 16], {x, gridPts}],
  "tanh_f1" -> Table[N[f1Tanh[SetPrecision[x, 30]], 16], {x, gridPts}],
  "tanh_f2" -> Table[N[f2Tanh[SetPrecision[x, 30]], 16], {x, gridPts}],
  "ramp_in" -> rampSeq,
  "ramp_out" -> runSeq[rampSeq],
  "sine_in" -> sineSeq,
  "sine_out" -> runSeq[sineSeq],
  "quiet_in" -> quietSeq,
  "quiet_out" -> runSeq[quietSeq]
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
