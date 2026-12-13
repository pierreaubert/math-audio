(* math-qa case math-qa.opt-linear-penalty-stack.v1.
   Exact stacked linear constraint optimization:
   Minimize f(x, y) = (x + 1)^2 + (y + 1)^2 on [-3, 3]^2
   subject to stacked linear constraints:
     empty (0 x 0) stacked with
     c1: x + y >= 2   (lb = 2, ub = Infinity)
     c2: x - y <= 0   (lb = -Infinity, ub = 0)
   Exact constrained minimum is (1, 1) with f = 8.
   Also evaluate exact quadratic penalty at infeasible point (-1, -1):
     p1 = max(0, 2 - (-2))^2 = 16, p2 = 0 => w * 16.
*)

sol = Minimize[{(x + 1)^2 + (y + 1)^2, x + y >= 2 && x - y <= 0 && -3 <= x <= 3 && -3 <= y <= 3}, {x, y}];
minF = N[sol[[1]], 16];
minXY = N[{x, y} /. sol[[2]], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-linear-penalty-stack.v1",
  "min_f" -> minF,
  "min_x" -> minXY
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
