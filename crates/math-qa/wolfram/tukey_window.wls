(* Oracle: Exact TukeyWindow[x, alpha] sampled at x = i/(N - 1) - 1/2
   for i = 0 .. N - 1, covering even/odd lengths, alpha = 0, small alpha,
   fractional half-taper (N=10, alpha=0.5), and Hann equivalence (alpha=1). *)

tukeySamples[n_, alpha_] := Table[
  N[TukeyWindow[i/(n - 1) - 1/2, alpha], 16],
  {i, 0, n - 1}
];

cases = {
  {"n5_a0p15", 5, 3/20},
  {"n10_a0p5", 10, 1/2},
  {"n10_a1p0", 10, 1},
  {"n11_a0p5", 11, 1/2},
  {"n16_a0p25", 16, 1/4},
  {"n16_a0p0", 16, 0}
};

out = <|
  "case" -> "math-qa.tukey-window.v1",
  "cases" -> Table[
    <|
      "id" -> c[[1]],
      "n" -> c[[2]],
      "alpha" -> N[c[[3]], 16],
      "values" -> tukeySamples[c[[2]], c[[3]]]
    |>,
    {c, cases}
  ]
|>;

Print[ExportString[out, "RawJSON", "Compact" -> True]];
