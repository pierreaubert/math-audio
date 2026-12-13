(* math-qa case math-qa.test-functions.v1.
   Closed-form reference values for the optimisation test functions at
   fixed points. Guards against transcription drift between the
   mathematical definitions and the Rust implementations, including the
   complex/constrained literature benchmarks audited in 2026-12. *)

Off[General::munfl];
sphere[x_] := Total[x^2];
rosenbrock[x_] := Total[
  Table[100 (x[[i + 1]] - x[[i]]^2)^2 + (1 - x[[i]])^2, {i, Length[x] - 1}]
];
rastrigin[x_] := 10 Length[x] + Total[#^2 - 10 Cos[2 Pi #] & /@ x];
ackley[x_] := Module[{n = Length[x]},
  -20 Exp[-0.2 Sqrt[Total[x^2]/n]] - Exp[Total[Cos[2 Pi #] & /@ x]/n] + 20 + E
];
(* Matches math-test-functions's katsuura variant: j = 1..20, factor = 100 / n^2,
   no 10/n^1.2 outer exponent (differs from CEC-2013). *)
katsuura[x_] := Module[{n = Length[x], prod = 1.},
  Do[
    prod *= (1. + i * Total[Table[Abs[2^j * x[[i]] - Round[2^j * x[[i]]]] / 2^j, {j, 1, 20}]]) ,
    {i, 1, n}
  ];
  (100. / n^2) * prod - (100. / n^2)
];
pinter[x_] := Module[{n = Length[x], sum1, sum2, sum3},
  sum1 = Total[Table[i * x[[i]]^2, {i, 1, n}]];
  sum2 = Total[Table[
    With[{xm = x[[Mod[i - 2, n] + 1]], xi = x[[i]], xp = x[[Mod[i, n] + 1]]},
      20 * i * Sin[xm * Sin[xi] + Sin[xp]]^2
    ],
    {i, 1, n}
  ]];
  sum3 = Total[Table[
    With[{xm = x[[Mod[i - 2, n] + 1]], xi = x[[i]], xp = x[[Mod[i, n] + 1]]},
      i * Log10[1. + i * (xm^2 - 2 xi + 3 xp - Cos[xi] + 1.)^2]
    ],
    {i, 1, n}
  ]];
  sum1 + sum2 + sum3
];
xinSheYangN4[x_] := (Total[Sin[#]^2 & /@ x] - Exp[-Total[#^2 & /@ x]]) * Exp[-Total[Sin[Sqrt[Abs[#]]]^2 & /@ x]];
expandedGriewankRosenbrock[x_] := Module[{n = Length[x], sum = 0., f},
  Do[
    With[{xi = x[[i]], xnext = x[[Mod[i, n] + 1]]},
      f = 100. * (xi^2 - xnext)^2 + (xi - 1.)^2;
      sum += f^2 / 4000. - Cos[f] + 1.
    ],
    {i, 1, n}
  ];
  sum
];
binhKornC1[x_] := (x[[1]] - 5.)^2 + x[[2]]^2 - 25.;
(* Jamil & Yang 2013 Ackley 2 (unimodal, no cosine factors). *)
ackleyN2[x_] := -200. Exp[-0.02 Sqrt[x[[1]]^2 + x[[2]]^2]];
(* SFU Levy N.13: x used directly (the w transform belongs to Levy). *)
levyN13[x_] := (Sin[3 Pi x[[1]]]^2 + (x[[1]] - 1.)^2 (1. + Sin[3 Pi x[[2]]]^2) + (x[[2]] - 1.)^2 (1. + Sin[2 Pi x[[2]]]^2));
(* BenchmarkFcns Xin-She Yang N.3, beta = 15, m = 5. *)
xinSheYangN3[x_] := (Exp[-Total[(# / 15.)^10 & /@ x]] - 2. Exp[-Total[#^2 & /@ x]] Product[Cos[xi]^2, {xi, x}]);
(* SFU Perm d, beta (beta = 0.5): zero at x = (1, 2, ..., d). *)
permDBeta[x_] := Module[{d = Length[x]},
  Total[Table[
    Total[Table[(j^i + 0.5) ((x[[j]] / j)^i - 1.), {j, 1, d}]]^2,
    {i, 1, d}
  ]]
];
ridge[x_] := x[[1]] + 100. Sqrt[Total[Drop[x, 1]^2]];
(* SFU Schaffer N.2: Sin[x1^2 - x2^2]^2 in numerator (not x1^2 + x2^2). *)
schafferN2[x_] := 0.5 + (Sin[x[[1]]^2 - x[[2]]^2]^2 - 0.5)/(1. + 0.001 (x[[1]]^2 + x[[2]]^2))^2;
(* Deterministic unit-weight Xin-She Yang N.1: Sum[|x_i|^i]. *)
xinSheYangN1[x_] := Total[Table[Abs[x[[i]]]^i, {i, 1, Length[x]}]];
(* Rosenbrock disk constraint g(x) = x1^2 + x2^2 - 2: minimum -2 at (0, 0). *)
rosenbrockDiskMin = Minimize[{x1^2 + x2^2 - 2, -1.5 <= x1 <= 1.5, -1.5 <= x2 <= 1.5}, {x1, x2}][[1]];

points = <|
  "sphere_123" -> {1., 2., 3.},
  "rosenbrock_11" -> {1., 1.},
  "rosenbrock_m11" -> {-1., 1.},
  "rastrigin_half" -> {0.5, -0.5},
  "ackley_00" -> {0., 0.},
  "ackley_11" -> {1., 1.},
  "katsuura_0" -> {0., 0.},
  "katsuura_asym" -> {0.15, -0.35},
  "pinter_0" -> {0., 0., 0.},
  "pinter_asym" -> {0.3, -0.7, 0.5},
  "xsy4_0" -> {0., 0.},
  "xsy4_asym" -> {0.4, -0.6},
  "egr_11" -> {1., 1.},
  "egr_asym" -> {0.5, -0.25, 0.75},
  "binh_korn_c1" -> {2., 3.},
  "ackley_n2_00" -> {0., 0.},
  "ackley_n2_asym" -> {0.5, 0.25},
  "levy_n13_00" -> {0., 0.},
  "levy_n13_asym" -> {2., 0.5},
  "xsy3_00" -> {0., 0.},
  "xsy3_12" -> {1., 2.},
  "perm_d_12" -> {1., 2.},
  "perm_d_21" -> {2., 1.},
  "ridge_m50" -> {-5., 0.},
  "ridge_12" -> {1., 2.},
  "schaffer_n2_11" -> {1., 1.},
  "schaffer_n2_21" -> {2., 1.},
  "xsy1_12" -> {1., 2.},
  "xsy1_m23" -> {-2., 3.}
|>;
payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.test-functions.v1",
  "values" -> <|
    "sphere_123" -> N[sphere[points["sphere_123"]], 16],
    "rosenbrock_11" -> N[rosenbrock[points["rosenbrock_11"]], 16],
    "rosenbrock_m11" -> N[rosenbrock[points["rosenbrock_m11"]], 16],
    "rastrigin_half" -> N[rastrigin[points["rastrigin_half"]], 16],
    "ackley_00" -> N[ackley[points["ackley_00"]], 16],
    "ackley_11" -> N[ackley[points["ackley_11"]], 16],
    "katsuura_0" -> N[katsuura[points["katsuura_0"]], 16],
    "katsuura_asym" -> N[katsuura[points["katsuura_asym"]], 16],
    "pinter_0" -> N[pinter[points["pinter_0"]], 16],
    "pinter_asym" -> N[pinter[points["pinter_asym"]], 16],
    "xsy4_0" -> N[xinSheYangN4[points["xsy4_0"]], 16],
    "xsy4_asym" -> N[xinSheYangN4[points["xsy4_asym"]], 16],
    "egr_11" -> N[expandedGriewankRosenbrock[points["egr_11"]], 16],
    "egr_asym" -> N[expandedGriewankRosenbrock[points["egr_asym"]], 16],
    "binh_korn_c1" -> N[binhKornC1[points["binh_korn_c1"]], 16],
    "ackley_n2_00" -> N[ackleyN2[points["ackley_n2_00"]], 16],
    "ackley_n2_asym" -> N[ackleyN2[points["ackley_n2_asym"]], 16],
    "levy_n13_00" -> N[levyN13[points["levy_n13_00"]], 16],
    "levy_n13_asym" -> N[levyN13[points["levy_n13_asym"]], 16],
    "xsy3_00" -> N[xinSheYangN3[points["xsy3_00"]], 16],
    "xsy3_12" -> N[xinSheYangN3[points["xsy3_12"]], 16],
    "perm_d_12" -> N[permDBeta[points["perm_d_12"]], 16],
    "perm_d_21" -> N[permDBeta[points["perm_d_21"]], 16],
    "ridge_m50" -> N[ridge[points["ridge_m50"]], 16],
    "ridge_12" -> N[ridge[points["ridge_12"]], 16],
    "schaffer_n2_11" -> N[schafferN2[points["schaffer_n2_11"]], 16],
    "schaffer_n2_21" -> N[schafferN2[points["schaffer_n2_21"]], 16],
    "xsy1_12" -> N[xinSheYangN1[points["xsy1_12"]], 16],
    "xsy1_m23" -> N[xinSheYangN1[points["xsy1_m23"]], 16],
    "rosenbrock_disk_min" -> N[rosenbrockDiskMin, 16]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
