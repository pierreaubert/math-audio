(* math-qa case math-qa.opt-nonlinear-constraint-bounds.v1.
   Verify interval classification and quadratic penalty for lb <= f(x) <= ub
   when lb and ub span extreme finite scales (e.g. [-9*10^307, 9*10^307]
   where |lb| + |ub| and |ub - lb| overflow IEEE 754 binary64) as well as
   equality, one-sided, and two-sided finite intervals. *)

intervalPenalty[x_, lb_, ub_, wIneq_, wEq_] := Module[
  {isEq},
  isEq = NumericQ[lb] && NumericQ[ub] && Abs[lb] < Infinity && Abs[ub] < Infinity &&
    Abs[ub - lb] <= 10^-12 * Max[Abs[lb] + Abs[ub], 1];
  If[isEq,
    wEq * (x - lb)^2,
    (If[ub < Infinity, wIneq * Max[0, x - ub]^2, 0]) +
    (If[lb > -Infinity, wIneq * Max[0, lb - x]^2, 0])
  ]
];

huge = 9 * 10^307;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-nonlinear-constraint-bounds.v1",
  "huge_interval_at_zero" -> N[intervalPenalty[0, -huge, huge, 7, 11], 16],
  "huge_interval_at_100" -> N[intervalPenalty[100, -huge, huge, 7, 11], 16],
  "huge_equality_at_half" -> N[intervalPenalty[huge, huge, huge, 7, 11], 16],
  "near_equality_at_2" -> N[intervalPenalty[2, 1, 1 + 10^-13, 7, 11], 16],
  "upper_only_at_2" -> N[intervalPenalty[2, -Infinity, 10, 7, 11], 16],
  "upper_only_at_12" -> N[intervalPenalty[12, -Infinity, 10, 7, 11], 16],
  "two_sided_at_0" -> N[intervalPenalty[0, 1, 3, 7, 11], 16],
  "two_sided_at_2" -> N[intervalPenalty[2, 1, 3, 7, 11], 16],
  "two_sided_at_4" -> N[intervalPenalty[4, 1, 3, 7, 11], 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
