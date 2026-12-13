(* math-qa case math-qa.cobyla-bounds-lp.v1.
   1. Constrained 1D minimization of f(x) = Sqrt[1 - x] + (x - 0.3)^2 on [0, 1]
      from x0 = 0.8 with rhobeg = 1.0: all probes must stay within [0, 1]
      (the missing minus sign in initial simplex step probed x = 1.2 > 1 -> NaN).
   2. 2D constrained minimization of f(x, y) = -(x + y) subject to
      x >= 1, y >= 1, x^2 + y^2 <= 4: exact optimum at (Sqrt[2], Sqrt[2]),
      value -2 Sqrt[2]. Exercises Powell's trstlp active-set exchange at nact == n. *)

Off[General::munfl];
sol1 = NMinimize[{Sqrt[1 - x] + (x - 3/10)^2, 0 <= x <= 1}, x, WorkingPrecision -> 24];
sol2 = Minimize[{-(x + y), x >= 1, y >= 1, x^2 + y^2 <= 4}, {x, y}];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.cobyla-bounds-lp.v1",
  "case1_x" -> N[x /. sol1[[2]], 16],
  "case1_fun" -> N[sol1[[1]], 16],
  "case2_x" -> N[x /. sol2[[2]], 16],
  "case2_y" -> N[y /. sol2[[2]], 16],
  "case2_fun" -> N[sol2[[1]], 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
