(* math-qa case math-qa.bayesian-qei-1.v1.
   Exact 1D minimization of f(x) = (x - 1)^2 on [-5, 5].
   Default BayesOptConfig (batch_size = 1, QExpectedImprovement) must
   maximize Expected Improvement (minimizing f -> 0 at x = 1), never
   maximize GP mean (which drives candidates to x = -5 with f = 36). *)

Off[General::munfl];
sol = Minimize[{(x - 1)^2, -5 <= x <= 5}, x];
minVal = sol[[1]];
minX = x /. sol[[2]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.bayesian-qei-1.v1",
  "min_x" -> N[minX, 16],
  "min_fun" -> N[minVal, 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
