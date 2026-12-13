(* math-qa case math-qa.comb-ripple.v1.
   Exact peak-to-peak comb-filter ripple of H(w) = 1 + g Exp[-I w dt]:
   max |H| = 1 + g, min |H| = |1 - g|, so
   ripple_dB(g) = 20 Log10[(1 + g) / Abs[1 - g]].
   For g > 1 (reflection hotter than direct sound), min |H| = g - 1 > 0,
   so the ripple is finite (and symmetric under g <-> 1/g), NOT Infinity. *)

Off[General::munfl];
combRippleDb[g_] := Module[{maxH, minH},
  maxH = Maximize[{ComplexExpand[Abs[1 + g Exp[-I phi]]], 0 <= phi <= 2 Pi}, phi][[1]];
  minH = Minimize[{ComplexExpand[Abs[1 + g Exp[-I phi]]], 0 <= phi <= 2 Pi}, phi][[1]];
  20 Log10[maxH / minH]
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.comb-ripple.v1",
  "values" -> <|
    "g_0p5" -> N[combRippleDb[1/2], 16],
    "g_1p5" -> N[combRippleDb[3/2], 16],
    "g_1p8" -> N[combRippleDb[9/5], 16]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
