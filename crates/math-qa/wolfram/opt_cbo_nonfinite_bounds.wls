(* math-qa case math-qa.opt-cbo-nonfinite-bounds.v1.
   Exact constrained minima for:
   1) Piecewise refusal domain (x0 >= 1.2, x1 <= 0.5) with active constraint 3.5 - x0 <= 0:
      min (x0 - 2.0)^2 + (x1 + 4.3)^2  s.t. 3.5 - x0 <= 0, -10 <= x0 <= 10, -10 <= x1 <= 10
   2) Zero-width bound in dim 0 (x0 == 1.0, x1 in [-50, 50]):
      min (x0 - 1)^2 + (x1 - 2.345)^2  s.t. 2.7 - x1 <= 0
   3) Disparate parameter scales ([0, 1e-8] x [0, 1e6]):
      min (10^8 * x0 - 0.3)^2 + (10^-6 * x1 - 0.7)^2  s.t. 0.5 - 10^-6 * x1 <= 0
   4) IEEE-754 f64 span overflow boundary: 2 * 10^308 > $MaxMachineNumber *)

Off[General::munfl];

sol1 = Minimize[{(x0 - 2)^2 + (x1 + 43/10)^2, 35/10 - x0 <= 0, 12/10 <= x0 <= 10, -10 <= x1 <= 5/10}, {x0, x1}];
optF1 = sol1[[1]];
optX1 = {x0, x1} /. sol1[[2]];

sol2 = Minimize[{(x0 - 1)^2 + (x1 - 2345/1000)^2, x0 == 1, -50 <= x1 <= 50, 27/10 - x1 <= 0}, {x0, x1}];
optF2 = sol2[[1]];
optX2 = {x0, x1} /. sol2[[2]];

sol3u = Minimize[{(u0 - 3/10)^2 + (u1 - 7/10)^2, 0 <= u0 <= 1, 0 <= u1 <= 1, 1/2 - u1 <= 0}, {u0, u1}];
optF3 = sol3u[[1]];
optX3 = {10^-8 * u0, 10^6 * u1} /. sol3u[[2]];

overflowHalf = 10^308;
spanOverflows = TrueQ[2 * overflowHalf > $MaxMachineNumber];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-cbo-nonfinite-bounds.v1",
  "case1_fun" -> N[optF1, 16],
  "case1_x" -> N[optX1, 16],
  "case2_fun" -> N[optF2, 16],
  "case2_x" -> N[optX2, 16],
  "case3_fun" -> N[optF3, 16],
  "case3_x" -> N[optX3, 16],
  "overflow_half" -> N[overflowHalf, 16],
  "span_overflows" -> spanOverflows
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
