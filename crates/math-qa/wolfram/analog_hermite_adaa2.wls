(* math-qa case math-qa.analog-hermite-adaa2.v1.
   Independent Wolfram oracle for HermiteAdaaProcessor (ADAA1 and tent-kernel ADAA2)
   on f(x) = Tanh[x] across:
   1. Symmetric crests (x[n] == x[n-2]) where divided-difference ADAA2 fails
   2. f = fs / 3 tone where divided-difference ADAA2 has a complete null
   3. Quiet -60 dBFS sine where spline-derivative mismatch blows up small deltas
   4. Near-equal consecutive samples (delta ~ 1e-5, 1e-8)
   5. Large-signal nonlinear sine *)

Off[General::munfl];

clean[v_] := If[Abs[v] < 10^-18, 0, N[v, 16]];

tentOut[xm2_, xm1_, x0_] := Module[{tail, lead},
  tail = If[xm2 == xm1, 0.5 * Tanh[xm1],
    NIntegrate[t * Tanh[xm2 + t * (xm1 - xm2)], {t, 0, 1}, WorkingPrecision -> 24]];
  lead = If[xm1 == x0, 0.5 * Tanh[x0],
    NIntegrate[(1 - t) * Tanh[xm1 + t * (x0 - xm1)], {t, 0, 1}, WorkingPrecision -> 24]];
  clean[tail + lead]
];

runAdaa2[seq_] := Module[{s = SetPrecision[seq, 30], ext, n},
  ext = Join[{s[[1]], s[[1]]}, s];
  n = Length[s];
  Table[tentOut[ext[[k]], ext[[k + 1]], ext[[k + 2]]], {k, 1, n}]
];

adaa1Step[xm1_, x0_] := If[xm1 == x0,
  clean[Tanh[x0]],
  clean[NIntegrate[Tanh[xm1 + t * (x0 - xm1)], {t, 0, 1}, WorkingPrecision -> 24]]
];

runAdaa1[seq_] := Module[{s = SetPrecision[seq, 30], n},
  n = Length[s];
  Table[If[k == 1, clean[Tanh[s[[1]]]], adaa1Step[s[[k - 1]], s[[k]]]], {k, 1, n}]
];

crestSeq = {0.0, 2.0, 0.0, -2.0, 0.0};
fs3Seq = Table[clean[0.05 * Sin[2 * Pi * k / 3]], {k, 0, 14}];
quietSeq = Table[clean[0.001 * Sin[2 * Pi * 0.05 * k]], {k, 0, 19}];
nearEqualSeq = {0.0, 0.7, 0.70001, 0.69998, 0.7000005, 1.5, 1.50000001};
sineSeq = Table[clean[1.8 * Sin[2 * Pi * 0.17 * k]], {k, 0, 11}];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.analog-hermite-adaa2.v1",
  "crest_in" -> crestSeq,
  "crest_adaa2_out" -> runAdaa2[crestSeq],
  "fs3_in" -> fs3Seq,
  "fs3_adaa2_out" -> runAdaa2[fs3Seq],
  "quiet_in" -> quietSeq,
  "quiet_adaa2_out" -> runAdaa2[quietSeq],
  "near_equal_in" -> nearEqualSeq,
  "near_equal_adaa1_out" -> runAdaa1[nearEqualSeq],
  "near_equal_adaa2_out" -> runAdaa2[nearEqualSeq],
  "sine_in" -> sineSeq,
  "sine_adaa1_out" -> runAdaa1[sineSeq],
  "sine_adaa2_out" -> runAdaa2[sineSeq]
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
