(* math-qa case math-qa.opt-de-integrality-polish.v1.
   1) Mixed-integer problem:
      Minimize f(x, y) = (x - 12/5)^2 + (y - 17/10)^2
      subject to x in Integers, 0 <= x <= 4, 0 <= y <= 4.
      Exact MINLP optimum: x = 2, y = 1.7, f = 0.16.
   2) Fixed-bounds penalty:
      At fixed (x, y) = (2, 2) with inequality x - 1 <= 0 (weight 10):
      f(2, 2) + 10 * max(2 - 1, 0)^2 = (2 - 12/5)^2 + (2 - 17/10)^2 + 10 = 10.25. *)

Off[General::munfl];

f[x_, y_] := (x - 12/5)^2 + (y - 17/10)^2;
candidates = Table[
  Module[{sub = Minimize[{f[k, y], 0 <= y <= 4}, y]},
    {sub[[1]], k, y /. sub[[2]]}
  ],
  {k, 0, 4}
];
best = First[MinimalBy[candidates, First]];
minlpF = N[best[[1]], 16];
minlpXY = N[{best[[2]], best[[3]]}, 16];

fixedPenalizedF = N[f[2, 2] + 10 * Max[2 - 1, 0]^2, 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-de-integrality-polish.v1",
  "minlp_min_f" -> minlpF,
  "minlp_min_x" -> minlpXY,
  "fixed_penalized_f" -> fixedPenalizedF
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
