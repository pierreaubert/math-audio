(* math-qa case math-qa.lm-small-scale.v1.
   Well-conditioned tiny-scale linear least-squares problem:
   residual r(x) = {10^-7 (x1 - 3), 10^-7 (x2 + 2)} has normal matrix
   J^T J = 10^-14 I_2 (condition number 1) and exact minimizer {3, -2}.
   Pinning the pivot threshold to 10^-12 * max(1, ||A||) falsely declares
   J^T J singular and stalls at the initial guess. *)

Off[General::munfl];
a = 10^-14 IdentityMatrix[2];
b = 10^-14 {3, -2};
sol = LinearSolve[a, b];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.lm-small-scale.v1",
  "x" -> (N[#, 16] & /@ sol)
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
