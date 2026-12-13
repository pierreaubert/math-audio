(* Oracle: Runarsson & Yao (2000) constrained problem with two disjoint
   feasible regions separated by an infeasible barrier.
   Minimize f(x, y) = (x + 3)^2 + (y + 3)^2 on [-4, 4]^2
   subject to g(x, y) = Min[-(x + y), (x + 3)^2 + (y + 3)^2 - 0.15^2] <= 0.
   Large feasible half-space x + y >= 0 has local minimum (0, 0) with f = 18;
   global feasible pocket around (-3, -3) has f = 0. *)

f[x_, y_] := (x + 3)^2 + (y + 3)^2;
g[x_, y_] := Min[-(x + y), (x + 3)^2 + (y + 3)^2 - (3/20)^2];

globalSol = Minimize[{f[x, y], g[x, y] <= 0, -4 <= x <= 4, -4 <= y <= 4}, {x, y}];
localSol = Minimize[{f[x, y], -(x + y) <= 0, -4 <= x <= 4, -4 <= y <= 4}, {x, y}];

out = <|
  "case" -> "math-qa.isres-stochastic-ranking.v1",
  "global_min_f" -> N[globalSol[[1]], 16],
  "global_min_x" -> N[{x, y} /. globalSol[[2]], 16],
  "local_basin_f" -> N[localSol[[1]], 16],
  "pocket_radius" -> 0.15
|>;

Print[ExportString[out, "RawJSON", "Compact" -> True]];
