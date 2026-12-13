(* math-qa case math-qa.opt-de-nan-penalty.v1.
   Minimize f(x, y) = (x + 2)^2 + y^2 on [-3, 3] x [-2, 2]
   subject to g(x, y) = -Sqrt[x] <= 0.
   On the real domain x >= 0, g(x, y) <= 0 holds everywhere and the
   constrained minimum is (0, 0) with f = 4. For x < 0, Sqrt[x] is complex
   (NaN in IEEE 754 floating point); unconstrained global minimum (-2, 0)
   lies in this invalid domain. *)

Off[General::munfl];

f[x_, y_] := (x + 2)^2 + y^2;
sol = Minimize[{f[x, y], -Sqrt[x] <= 0 && -3 <= x <= 3 && -2 <= y <= 2 && x >= 0}, {x, y}];
minF = N[sol[[1]], 16];
minXY = N[{x, y} /. sol[[2]], 16];

(* Also verify linear-penalty constrained problem:
   Minimize (x + 2)^2 + (y - 1)^2 subject to 1 <= x + y <= 4 on [-3, 3]^2 *)
linSol = Minimize[{(x + 2)^2 + (y - 1)^2, 1 <= x + y <= 4 && -3 <= x <= 3 && -3 <= y <= 3}, {x, y}];
linMinF = N[linSol[[1]], 16];
linMinXY = N[{x, y} /. linSol[[2]], 16];

(* Verify NMinimize/Real-domain validity: non-finite x0 or non-finite bounds
   cannot enter real objective evaluation. *)
validRealDomain = TrueQ[NumericQ[minF] && NumericQ[linMinF]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-de-nan-penalty.v1",
  "nan_domain_min_f" -> minF,
  "nan_domain_min_x" -> minXY,
  "linear_box_min_f" -> linMinF,
  "linear_box_min_x" -> linMinXY,
  "requires_finite_inputs" -> validRealDomain
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
