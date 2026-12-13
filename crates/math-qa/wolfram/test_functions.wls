(* math-qa case math-qa.test-functions.v1.
   Closed-form reference values for all 127 public functions in
   math-test-functions/src/functions (126 benchmark/constraint functions +
   g09_optimum). Guards against transcription drift between the
   mathematical definitions and the Rust implementations. *)

Off[General::munfl];

(* --- Benchmark & Constraint Definitions --- *)
ackley[x_] := Module[{n = Length[x]},
  -20. Exp[-0.2 Sqrt[Total[x^2]/n]] - Exp[Total[Cos[2 Pi #] & /@ x]/n] + 20. + E
];
ackleyN2[x_] := -200. Exp[-0.02 Sqrt[x[[1]]^2 + x[[2]]^2]];
ackleyN3[x_] := -200. Exp[-0.02 Sqrt[x[[1]]^2 + x[[2]]^2]] + 5. Exp[Cos[3. x[[1]]] + Sin[3. x[[2]]]];
alpineN1[x_] := Total[Abs[# Sin[#] + 0.1 #] & /@ x];
alpineN2[x_] := -Times @@ (Sqrt[Max[#, 0.]] Sin[#] & /@ x);
beale[x_] := (1.5 - x[[1]] + x[[1]] x[[2]])^2 + (2.25 - x[[1]] + x[[1]] x[[2]]^2)^2 + (2.625 - x[[1]] + x[[1]] x[[2]]^3)^2;
bentCigar[x_] := If[Length[x] == 0, 0., x[[1]]^2 + 10.^6 Total[Drop[x, 1]^2]];
bentCigarAlt[x_] := bentCigar[x];
binhKornC1[x_] := (x[[1]] - 5.)^2 + x[[2]]^2 - 25.;
binhKornC2[x_] := 7.7 - ((x[[1]] - 8.)^2 + (x[[2]] + 3.)^2);
binhKornWeighted[x_] := 4. x[[1]]^2 + 4. x[[2]]^2;
bird[x_] := Sin[x[[1]]] Exp[(1. - Cos[x[[2]]])^2] + Cos[x[[2]]] Exp[(1. - Sin[x[[1]]])^2] + (x[[1]] - x[[2]])^2;
bohachevsky1[x_] := x[[1]]^2 + 2. x[[2]]^2 - 0.3 Cos[3 Pi x[[1]]] - 0.4 Cos[4 Pi x[[2]]] + 0.7;
bohachevsky2[x_] := x[[1]]^2 + 2. x[[2]]^2 - 0.3 Cos[3 Pi x[[1]]] Cos[4 Pi x[[2]]] + 0.3;
bohachevsky3[x_] := x[[1]]^2 + 2. x[[2]]^2 - 0.3 Cos[3 Pi x[[1]] + 4 Pi x[[2]]] + 0.3;
booth[x_] := (x[[1]] + 2. x[[2]] - 7.)^2 + (2. x[[1]] + x[[2]] - 5.)^2;
branin[x_] := Module[{b = 5.1/(4 Pi^2), c = 5./Pi, t = 1./(8 Pi)},
  (x[[2]] - b x[[1]]^2 + c x[[1]] - 6.)^2 + 10. (1. - t) Cos[x[[1]]] + 10.
];
brown[x_] := Total[Table[(x[[i]]^2)^(x[[i + 1]]^2 + 1.) + (x[[i + 1]]^2)^(x[[i]]^2 + 1.), {i, Length[x] - 1}]];
bukinN6[x_] := 100. Sqrt[Abs[x[[2]] - 0.01 x[[1]]^2]] + 0.01 Abs[x[[1]] + 10.];
chungReynolds[x_] := Total[x^2]^2;
cigar[x_] := bentCigar[x];
colville[x_] := Module[{x1 = x[[1]], x2 = x[[2]], x3 = If[Length[x] > 2, x[[3]], 1.], x4 = If[Length[x] > 3, x[[4]], 1.]},
  100. (x1^2 - x2)^2 + (x1 - 1.)^2 + (x3 - 1.)^2 + 90. (x3^2 - x4)^2 + 10.1 ((x2 - 1.)^2 + (x4 - 1.)^2) + 19.8 (x2 - 1.) (x4 - 1.)
];
cosineMixture[x_] := -0.1 Total[Cos[5 Pi #] & /@ x] + Total[x^2];
crossInTray[x_] := -0.0001 (Abs[Sin[x[[1]]] Sin[x[[2]]]] Exp[Abs[100. - Sqrt[x[[1]]^2 + x[[2]]^2]/Pi]] + 1.)^0.1;
deJongStep2[x_] := Total[Floor[# + 0.5]^2 & /@ x];
dejongF5Foxholes[x_] := Module[{a1, a2},
  a1 = Flatten[Table[{-32., -16., 0., 16., 32.}, {5}]];
  a2 = Flatten[Table[ConstantArray[v, 5], {v, {-32., -16., 0., 16., 32.}}]];
  1./(0.002 + Total[Table[1./(j + (x[[1]] - a1[[j]])^6 + (x[[2]] - a2[[j]])^6), {j, 1, 25}]])
];
differentPowers[x_] := Total[Table[Abs[x[[i]]]^(i + 1), {i, Length[x]}]];
discus[x_] := If[Length[x] == 0, 0., 10.^6 x[[1]]^2 + Total[Drop[x, 1]^2]];
dixonsPrice[x_] := If[Length[x] == 0, 0.,
  (x[[1]] - 1.)^2 + Total[Table[i (2. x[[i]]^2 - x[[i - 1]])^2, {i, 2, Length[x]}]]
];
dropWave[x_] := -(1. + Cos[12. Sqrt[x[[1]]^2 + x[[2]]^2]])/(0.5 (x[[1]]^2 + x[[2]]^2) + 2.);
easom[x_] := -Cos[x[[1]]] Cos[x[[2]]] Exp[-(x[[1]] - Pi)^2 - (x[[2]] - Pi)^2];
eggholder[x_] := -(x[[2]] + 47.) Sin[Sqrt[Abs[x[[2]] + x[[1]]/2. + 47.]]] - x[[1]] Sin[Sqrt[Abs[x[[1]] - x[[2]] - 47.]]];
elliptic[x_] := Module[{n = Length[x]},
  If[n == 0, 0., Total[Table[10.^(6. (i - 1.)/Max[n - 1, 1]) x[[i]]^2, {i, 1, n}]]]
];
epistaticMichalewicz[x_] := -Total[Table[Sin[x[[i]]] Sin[i x[[i]]^2/Pi]^20, {i, Length[x]}]] +
  0.1 Total[Table[Sin[x[[i]] x[[i + 1]]]^2, {i, Length[x] - 1}]];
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
exponential[x_] := -Exp[-0.5 Total[x^2]];
forrester2008[x_] := (6. x[[1]] - 2.)^2 Sin[12. x[[1]] - 4.];
freudensteinRoth[x_] := (-13. + x[[1]] + ((5. - x[[2]]) x[[2]] - 2.) x[[2]])^2 +
  (-29. + x[[1]] + ((x[[2]] + 1.) x[[2]] - 14.) x[[2]])^2;

(* CEC 2006 G04 *)
g04TermA[x_] := 85.334407 + 0.0056858 x[[2]] x[[5]] + 0.0006262 x[[1]] x[[4]] - 0.0022053 x[[3]] x[[5]];
g04TermB[x_] := 80.51249 + 0.0071317 x[[2]] x[[5]] + 0.0029955 x[[1]] x[[2]] + 0.0021813 x[[3]]^2;
g04TermC[x_] := 9.300961 + 0.0047026 x[[3]] x[[5]] + 0.0012547 x[[1]] x[[3]] + 0.0019085 x[[3]] x[[4]];
g04Objective[x_] := 5.3578547 x[[3]]^2 + 0.8356891 x[[1]] x[[5]] + 37.293239 x[[1]] - 40792.141;
g04C1[x_] := g04TermA[x] - 92.;
g04C2[x_] := -g04TermA[x];
g04C3[x_] := g04TermB[x] - 110.;
g04C4[x_] := -g04TermB[x] + 90.;
g04C5[x_] := g04TermC[x] - 25.;
g04C6[x_] := -g04TermC[x] + 20.;

(* CEC 2006 G06 *)
g06Objective[x_] := (x[[1]] - 10.)^3 + (x[[2]] - 20.)^3;
g06C1[x_] := -(x[[1]] - 5.)^2 - (x[[2]] - 5.)^2 + 100.;
g06C2[x_] := (x[[1]] - 6.)^2 + (x[[2]] - 5.)^2 - 82.81;

(* CEC 2006 G08 *)
g08Objective[x_] := -Sin[2 Pi x[[1]]]^3 Sin[2 Pi x[[2]]]/(x[[1]]^3 (x[[1]] + x[[2]]));
g08C1[x_] := x[[1]]^2 - x[[2]] + 1.;
g08C2[x_] := 1. - x[[1]] + (x[[2]] - 4.)^2;

(* CEC 2006 G09 *)
g09Optimum = {2.33049935, 1.95137236, -0.47754139, 4.36572624, -0.62448747, 1.03813099, 1.59422667};
g09Objective[x_] := (x[[1]] - 10.)^2 + 5. (x[[2]] - 12.)^2 + x[[3]]^4 + 3. (x[[4]] - 11.)^2 +
  10. x[[5]]^6 + 7. x[[6]]^2 + x[[7]]^4 - 4. x[[6]] x[[7]] - 10. x[[6]] - 8. x[[7]];
g09C1[x_] := -127. + 2. x[[1]]^2 + 3. x[[2]]^4 + x[[3]] + 4. x[[4]]^2 + 5. x[[5]];
g09C2[x_] := -282. + 7. x[[1]] + 3. x[[2]] + 10. x[[3]]^2 + x[[4]] - x[[5]];
g09C3[x_] := -196. + 23. x[[1]] + x[[2]]^2 + 6. x[[6]]^2 - 8. x[[7]];
g09C4[x_] := 4. x[[1]]^2 + x[[2]]^2 - 3. x[[1]] x[[2]] + 2. x[[3]]^2 + 5. x[[6]] - 11. x[[7]];

(* CEC 2006 G24 *)
g24Objective[x_] := -x[[1]] - x[[2]];
g24C1[x_] := -2. x[[1]]^4 + 8. x[[1]]^3 - 8. x[[1]]^2 + x[[2]] - 2.;
g24C2[x_] := -4. x[[1]]^4 + 32. x[[1]]^3 - 88. x[[1]]^2 + 96. x[[1]] + x[[2]] - 36.;

goldsteinPrice[x_] := Module[{x1 = x[[1]], x2 = x[[2]], t1, t2},
  t1 = 1. + (x1 + x2 + 1.)^2 (19. - 14. x1 + 3. x1^2 - 14. x2 + 6. x1 x2 + 3. x2^2);
  t2 = 30. + (2. x1 - 3. x2)^2 (18. - 32. x1 + 12. x1^2 + 48. x2 - 36. x1 x2 + 27. x2^2);
  t1 * t2
];
gramacyLee2012[x_] := If[x[[1]] == 0., 5. Pi + (x[[1]] - 1.)^4, Sin[10. Pi x[[1]]]/(2. x[[1]]) + (x[[1]] - 1.)^4];
gramacyLeeFunction[x_] := Exp[x[[1]] (x[[1]] - 0.5) (x[[1]] - 1.)] + x[[1]]^2/10.;
griewank[x_] := 1. + Total[x^2]/4000. - Times @@ Table[Cos[x[[i]]/Sqrt[i]], {i, Length[x]}];
griewank2[x_] := griewank[x];
happycat[x_] := Module[{n = Length[x], s2 = Total[x^2], sx = Total[x]},
  Abs[s2 - n]^0.25 + (0.5 s2 + sx)/n + 0.5
];
happyCat[x_] := happycat[x];
hartman3d[x_] := Module[{a, c, p},
  a = {{3., 10., 30.}, {0.1, 10., 35.}, {3., 10., 30.}, {0.1, 10., 35.}};
  c = {1., 1.2, 3., 3.2};
  p = {{0.3689, 0.1170, 0.2673}, {0.4699, 0.4387, 0.7470}, {0.1091, 0.8732, 0.5547}, {0.03815, 0.5743, 0.8828}};
  -Total[Table[c[[i]] Exp[-Total[Table[a[[i, j]] (x[[j]] - p[[i, j]])^2, {j, 3}]]], {i, 4}]]
];
hartman4d[x_] := Module[{a, c, p},
  a = {{10., 3., 17., 3.5}, {0.05, 10., 17., 0.1}, {3., 3.5, 1.7, 10.}, {17., 8., 0.05, 10.}};
  c = {1., 1.2, 3., 3.2};
  p = {{0.1312, 0.1696, 0.5569, 0.0124}, {0.2329, 0.4135, 0.8307, 0.3736},
       {0.2348, 0.1451, 0.3522, 0.2883}, {0.4047, 0.8828, 0.8732, 0.5743}};
  -Total[Table[c[[i]] Exp[-Total[Table[a[[i, j]] (x[[j]] - p[[i, j]])^2, {j, 4}]]], {i, 4}]]
];
hartman6d[x_] := Module[{a, c, p},
  a = {{10., 3., 17., 3.5, 1.7, 8.}, {0.05, 10., 17., 0.1, 8., 14.},
       {3., 3.5, 1.7, 10., 17., 8.}, {17., 8., 0.05, 10., 0.1, 14.}};
  c = {1., 1.2, 3., 3.2};
  p = {{0.1312, 0.1696, 0.5569, 0.0124, 0.8283, 0.5886},
       {0.2329, 0.4135, 0.8307, 0.3736, 0.1004, 0.9991},
       {0.2348, 0.1451, 0.3522, 0.2883, 0.3047, 0.6650},
       {0.4047, 0.8828, 0.8732, 0.5743, 0.1091, 0.0381}};
  -Total[Table[c[[i]] Exp[-Total[Table[a[[i, j]] (x[[j]] - p[[i, j]])^2, {j, 6}]]], {i, 4}]]
];
himmelblau[x_] := (x[[1]]^2 + x[[2]] - 11.)^2 + (x[[1]] + x[[2]]^2 - 7.)^2;
holderTable[x_] := -Abs[Sin[x[[1]]] Cos[x[[2]]]] Exp[Abs[1. - Sqrt[x[[1]]^2 + x[[2]]^2]/Pi]];
(* Matches math-test-functions's katsuura variant: j = 1..20, factor = 100 / n^2,
   no 10/n^1.2 outer exponent (differs from CEC-2013). *)
katsuura[x_] := Module[{n = Length[x], prod = 1.},
  Do[
    prod *= (1. + i * Total[Table[Abs[2^j * x[[i]] - Round[2^j * x[[i]]]] / 2^j, {j, 1, 20}]]),
    {i, 1, n}
  ];
  (100. / n^2) * prod - (100. / n^2)
];
keanesBumpC1[x_] := 0.75 - Times @@ x;
keanesBumpC2[x_] := Total[x] - 7.5 Length[x];
keanesBumpObj[x_] := Module[{sc4 = Total[Cos[#]^4 & /@ x], pc2 = Times @@ (Cos[#]^2 & /@ x), denom},
  denom = Max[Sqrt[Total[Table[i x[[i]]^2, {i, Length[x]}]]], 10.^-12];
  -Abs[sc4 - 2. pc2]/denom
];
lampinenSimplified[x_] := -(Total[Table[5. x[[i]] - x[[i]]^2, {i, Min[4, Length[x]]}]] - Total[Drop[x, Min[4, Length[x]]]]);
langermann[x_] := Module[{a = {{3., 5.}, {5., 2.}, {2., 1.}, {1., 4.}, {7., 9.}}, c = {1., 2., 5., 2., 3.}},
  -Total[Table[
    With[{s = Total[Table[(x[[j]] - a[[i, j]])^2, {j, Min[2, Length[x]]}]]},
      c[[i]] Exp[-s/Pi] Cos[Pi s]
    ],
    {i, 5}
  ]]
];
levy[x_] := Module[{n = Length[x], w},
  If[n == 0, 0.,
    w = 1. + (# - 1.)/4. & /@ x;
    Sin[Pi w[[1]]]^2 +
      Total[Table[(w[[i]] - 1.)^2 (1. + 10. Sin[Pi w[[i]] + 1.]^2), {i, 1, n - 1}]] +
      (w[[n]] - 1.)^2 (1. + Sin[2 Pi w[[n]]]^2)
  ]
];
(* SFU Levy N.13: x used directly (the w transform belongs to Levy). *)
levyN13[x_] := Sin[3 Pi x[[1]]]^2 + (x[[1]] - 1.)^2 (1. + Sin[3 Pi x[[2]]]^2) + (x[[2]] - 1.)^2 (1. + Sin[2 Pi x[[2]]]^2);
levi13[x_] := levyN13[x];
matyas[x_] := 0.26 (x[[1]]^2 + x[[2]]^2) - 0.48 x[[1]] x[[2]];
mccormick[x_] := Sin[x[[1]] + x[[2]]] + (x[[1]] - x[[2]])^2 - 1.5 x[[1]] + 2.5 x[[2]] + 1.;
michalewicz[x_] := -Total[Table[Sin[x[[i]]] Sin[i x[[i]]^2/Pi]^20, {i, Length[x]}]];
mishrasBirdC[x_] := (x[[1]] + 5.)^2 + (x[[2]] + 5.)^2 - 25.;
mishrasBirdObj[x_] := Sin[x[[2]]] Exp[(1. - Cos[x[[1]]])^2] + Cos[x[[1]]] Exp[(1. - Sin[x[[2]]])^2] + (x[[1]] - x[[2]])^2;
periodic[x_] := 1. + Total[Sin[#]^2 & /@ x] - 0.1 Exp[-Total[x^2]];
perm0DBeta[x_] := Module[{d = Length[x]},
  Total[Table[
    Total[Table[(j + 0.5) (x[[j]]^i - (1./j)^i), {j, 1, d}]]^2,
    {i, 1, d}
  ]]
];
(* SFU Perm d, beta (beta = 0.5): zero at x = (1, 2, ..., d). *)
permDBeta[x_] := Module[{d = Length[x]},
  Total[Table[
    Total[Table[(j^i + 0.5) ((x[[j]] / j)^i - 1.), {j, 1, d}]]^2,
    {i, 1, d}
  ]]
];
pinter[x_] := Module[{n = Length[x], sum1, sum2, sum3},
  sum1 = Total[Table[i * x[[i]]^2, {i, 1, n}]];
  sum2 = Total[Table[
    With[{xm = x[[Mod[i - 2, n] + 1]], xi = x[[i]], xp = x[[Mod[i, n] + 1]]},
      20. * i * Sin[xm * Sin[xi] + Sin[xp]]^2
    ],
    {i, 1, n}
  ]];
  sum3 = Total[Table[
    With[{xm = x[[Mod[i - 2, n] + 1]], xi = x[[i]], xp = x[[Mod[i, n] + 1]]},
      i * Log10[1. + i * (xm^2 - 2. xi + 3. xp - Cos[xi] + 1.)^2]
    ],
    {i, 1, n}
  ]];
  sum1 + sum2 + sum3
];
powell[x_] := Total[Table[
  (x[[i]] + 10. x[[i + 1]])^2 + 5. (x[[i + 2]] - x[[i + 3]])^2 +
    (x[[i + 1]] - 2. x[[i + 2]])^4 + 10. (x[[i]] - x[[i + 3]])^4,
  {i, 1, Length[x] - 3, 4}
]];
powerSum[x_] := Module[{b = {8., 18., 44., 114.}, d = Min[Length[x], 4]},
  Total[Table[(Total[Table[x[[j]]^i, {j, 1, d}]] - b[[i]])^2, {i, 1, d}]]
];
qing[x_] := Total[Table[(x[[i]]^2 - i)^2, {i, Length[x]}]];
quadratic[x_] := Total[x^2];
quartic[x_] := Total[Table[i x[[i]]^4, {i, Length[x]}]];
rastrigin[x_] := 10. Length[x] + Total[#^2 - 10. Cos[2 Pi #] & /@ x];
ridge[x_] := If[Length[x] == 0, 0., x[[1]] + 100. Sqrt[Total[Drop[x, 1]^2]]];
rosenbrock[x_] := Total[Table[100. (x[[i + 1]] - x[[i]]^2)^2 + (1. - x[[i]])^2, {i, Length[x] - 1}]];
rosenbrockDiskC[x_] := x[[1]]^2 + x[[2]]^2 - 2.;
rosenbrockObj[x_] := 100. (x[[2]] - x[[1]]^2)^2 + (1. - x[[1]])^2;
rotatedHyperEllipsoid[x_] := Total[Table[Total[Take[x, i]^2], {i, Length[x]}]];
salomon[x_] := Module[{norm = Sqrt[Total[x^2]]}, 1. - Cos[2 Pi norm] + 0.1 norm];
salomonCorrected[x_] := Module[{norm = Sqrt[Total[x^2]]}, If[norm == 0., 0., 1. - Cos[2 Pi norm] + 0.1 norm]];
(* SFU Schaffer N.2: Sin[x1^2 - x2^2]^2 in numerator (not x1^2 + x2^2). *)
schafferN2[x_] := 0.5 + (Sin[x[[1]]^2 - x[[2]]^2]^2 - 0.5)/(1. + 0.001 (x[[1]]^2 + x[[2]]^2))^2;
schafferN4[x_] := 0.5 + (Cos[Sin[Abs[x[[1]]^2 - x[[2]]^2]]]^2 - 0.5)/(1. + 0.001 (x[[1]]^2 + x[[2]]^2))^2;
schwefel[x_] := 418.9829 Length[x] - Total[# Sin[Sqrt[Abs[#]]] & /@ x];
schwefel2[x_] := Total[Table[Total[Take[x, i]]^2, {i, Length[x]}]];
sharpRidge[x_] := If[Length[x] == 0, 0., x[[1]]^2 + 100. Sqrt[Total[Drop[x, 1]^2]]];
shekel[x_] := Module[{a, c, m = 10, d = Min[4, Length[x]]},
  a = {{4., 4., 4., 4.}, {1., 1., 1., 1.}, {8., 8., 8., 8.}, {6., 6., 6., 6.},
       {3., 7., 3., 7.}, {2., 9., 2., 9.}, {5., 5., 3., 3.}, {8., 1., 8., 1.},
       {6., 2., 6., 2.}, {7., 3.6, 7., 3.6}};
  c = {0.1, 0.2, 0.2, 0.4, 0.4, 0.6, 0.3, 0.7, 0.5, 0.5};
  -Total[Table[1./(Total[Table[(x[[j]] - a[[i, j]])^2, {j, 1, d}]] + c[[i]]), {i, 1, m}]]
];
shubert[x_] := Times @@ Table[Total[Table[i Cos[(i + 1) xj + i], {i, 1, 5}]], {xj, x}];
sixHumpCamel[x_] := (4. - 2.1 x[[1]]^2 + x[[1]]^4/3.) x[[1]]^2 + x[[1]] x[[2]] + (-4. + 4. x[[2]]^2) x[[2]]^2;
sphere[x_] := Total[x^2];
step[x_] := Total[Floor[# + 0.5]^2 & /@ x];
styblinskiTang2[x_] := 0.5 Total[(#^4 - 16. #^2 + 5. #) & /@ x];
sumOfDifferentPowers[x_] := Total[Table[Abs[x[[i]]]^(i + 1), {i, Length[x]}]];
sumSquares[x_] := Total[Table[i x[[i]]^2, {i, Length[x]}]];
tablet[x_] := discus[x];
threeHumpCamel[x_] := 2. x[[1]]^2 - 1.05 x[[1]]^4 + x[[1]]^6/6. + x[[1]] x[[2]] + x[[2]]^2;
trid[x_] := Total[(# - 1.)^2 & /@ x] - Total[Table[x[[i]] x[[i + 1]], {i, Length[x] - 1}]];
vincent[x_] := -Total[Sin[10. Log[#]] & /@ x];
whitley[x_] := Total[Flatten[Table[
  With[{t = 100. (x[[i]]^2 - x[[j]])^2 + (1. - x[[j]])^2},
    t^2/4000. - Cos[t] + 1.
  ],
  {i, Length[x]}, {j, Length[x]}
]]];
(* Deterministic unit-weight Xin-She Yang N.1: Sum[|x_i|^i]. *)
xinSheYangN1[x_] := Total[Table[Abs[x[[i]]]^i, {i, 1, Length[x]}]];
xinSheYangN2[x_] := Total[Abs /@ x] Exp[-Total[Sin[#^2] & /@ x]];
(* BenchmarkFcns Xin-She Yang N.3, beta = 15, m = 5. *)
xinSheYangN3[x_] := Exp[-Total[(# / 15.)^10 & /@ x]] - 2. Exp[-Total[x^2]] Product[Cos[xi]^2, {xi, x}];
xinSheYangN4[x_] := (Total[Sin[#]^2 & /@ x] - Exp[-Total[x^2]]) * Exp[-Total[Sin[Sqrt[Abs[#]]]^2 & /@ x]];
zakharov[x_] := Total[x^2] + With[{s2 = Total[Table[0.5 i x[[i]], {i, Length[x]}]]}, s2^2 + s2^4];
zakharov2[x_] := zakharov[x];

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

values = <|
  (* Existing 30 baseline keys *)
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
  "rosenbrock_disk_min" -> N[rosenbrockDiskMin, 16],

  (* Additional points for the 17 baseline functions *)
  "ackley_asym3d" -> N[ackley[{1.2, -0.7, 2.5}], 16],
  "ackley_n2_asym2" -> N[ackleyN2[{-1.75, 2.25}], 16],
  "binh_korn_c1_feas" -> N[binhKornC1[{1.5, 2.0}], 16],
  "binh_korn_c1_infeas" -> N[binhKornC1[{0.5, 2.9}], 16],
  "binh_korn_c1_min" -> N[binhKornC1[{5.0, 0.0}], 16],
  "egr_asym2" -> N[expandedGriewankRosenbrock[{-1.2, 0.8}], 16],
  "katsuura_asym2" -> N[katsuura[{0.37, -0.19, 0.41}], 16],
  "levy_n13_min" -> N[levyN13[{1.0, 1.0}], 16],
  "perm_d_asym" -> N[permDBeta[{-0.7, 1.3}], 16],
  "pinter_asym2" -> N[pinter[{-1.2, 2.4}], 16],
  "rastrigin_min" -> N[rastrigin[{0.0, 0.0}], 16],
  "rastrigin_asym" -> N[rastrigin[{1.2, -0.7, 0.35}], 16],
  "ridge_asym" -> N[ridge[{2.5, -1.5, 0.75}], 16],
  "rosenbrock_asym" -> N[rosenbrock[{0.3, -1.2, 0.7}], 16],
  "rosenbrock_disk_feas" -> N[rosenbrockDiskC[{0.6, -0.8}], 16],
  "rosenbrock_disk_infeas" -> N[rosenbrockDiskC[{1.2, 1.1}], 16],
  "schaffer_n2_min" -> N[schafferN2[{0.0, 0.0}], 16],
  "sphere_min" -> N[sphere[{0.0, 0.0, 0.0}], 16],
  "sphere_asym" -> N[sphere[{-1.5, 2.25}], 16],
  "xsy1_min" -> N[xinSheYangN1[{0.0, 0.0}], 16],
  "xsy3_asym" -> N[xinSheYangN3[{-2.5, 3.5}], 16],
  "xsy4_asym2" -> N[xinSheYangN4[{-1.8, 2.3, -0.9}], 16],

  (* Remaining 81 unconstrained / multimodal / unimodal functions *)
  "ackley_n3_min" -> N[ackleyN3[{0.682584, -0.36075}], 16],
  "ackley_n3_p1" -> N[ackleyN3[{1.5, -2.25}], 16],
  "ackley_n3_p2" -> N[ackleyN3[{-3.1, 0.8}], 16],

  "alpine_n1_min" -> N[alpineN1[{0.0, 0.0}], 16],
  "alpine_n1_p1" -> N[alpineN1[{1.3, -2.7}], 16],
  "alpine_n1_p2" -> N[alpineN1[{-0.4, 3.8, -1.2}], 16],

  "alpine_n2_min" -> N[alpineN2[{7.917, 7.917}], 16],
  "alpine_n2_p1" -> N[alpineN2[{1.5, 4.2}], 16],
  "alpine_n2_p2" -> N[alpineN2[{2.3, 6.7, 8.1}], 16],

  "beale_min" -> N[beale[{3.0, 0.5}], 16],
  "beale_p1" -> N[beale[{1.2, -0.7}], 16],
  "beale_p2" -> N[beale[{-2.1, 1.4}], 16],

  "bent_cigar_min" -> N[bentCigar[{0.0, 0.0}], 16],
  "bent_cigar_p1" -> N[bentCigar[{1.5, -0.25}], 16],
  "bent_cigar_p2" -> N[bentCigar[{-3.2, 0.4, -0.15}], 16],

  "bent_cigar_alt_min" -> N[bentCigarAlt[{0.0, 0.0}], 16],
  "bent_cigar_alt_p1" -> N[bentCigarAlt[{1.5, -0.25}], 16],
  "bent_cigar_alt_p2" -> N[bentCigarAlt[{-3.2, 0.4, -0.15}], 16],

  "bird_min1" -> N[bird[{4.70104, 3.15294}], 16],
  "bird_min2" -> N[bird[{-1.58214, -3.13024}], 16],
  "bird_p1" -> N[bird[{1.2, -2.3}], 16],
  "bird_p2" -> N[bird[{-3.5, 1.8}], 16],

  "bohachevsky1_min" -> N[bohachevsky1[{0.0, 0.0}], 16],
  "bohachevsky1_p1" -> N[bohachevsky1[{1.3, -2.7}], 16],
  "bohachevsky1_p2" -> N[bohachevsky1[{-0.4, 3.1}], 16],

  "bohachevsky2_min" -> N[bohachevsky2[{0.0, 0.0}], 16],
  "bohachevsky2_p1" -> N[bohachevsky2[{1.3, -2.7}], 16],
  "bohachevsky2_p2" -> N[bohachevsky2[{-0.4, 3.1}], 16],

  "bohachevsky3_min" -> N[bohachevsky3[{0.0, 0.0}], 16],
  "bohachevsky3_p1" -> N[bohachevsky3[{1.3, -2.7}], 16],
  "bohachevsky3_p2" -> N[bohachevsky3[{-0.4, 3.1}], 16],

  "booth_min" -> N[booth[{1.0, 3.0}], 16],
  "booth_p1" -> N[booth[{-2.5, 1.7}], 16],
  "booth_p2" -> N[booth[{4.2, -3.1}], 16],

  "branin_min1" -> N[branin[{-Pi, 12.275}], 16],
  "branin_min2" -> N[branin[{Pi, 2.275}], 16],
  "branin_min3" -> N[branin[{9.42478, 2.475}], 16],
  "branin_p1" -> N[branin[{-1.5, 7.2}], 16],
  "branin_p2" -> N[branin[{4.3, 1.8}], 16],

  "brown_min" -> N[brown[{0.0, 0.0}], 16],
  "brown_p1" -> N[brown[{0.7, -0.4}], 16],
  "brown_p2" -> N[brown[{1.2, 2.3, 0.5}], 16],

  "bukin_n6_min" -> N[bukinN6[{-10.0, 1.0}], 16],
  "bukin_n6_p1" -> N[bukinN6[{-7.5, -1.2}], 16],
  "bukin_n6_p2" -> N[bukinN6[{-12.3, 2.4}], 16],

  "chung_reynolds_min" -> N[chungReynolds[{0.0, 0.0}], 16],
  "chung_reynolds_p1" -> N[chungReynolds[{1.5, -2.5}], 16],
  "chung_reynolds_p2" -> N[chungReynolds[{-0.8, 3.1, 1.2}], 16],

  "cigar_min" -> N[cigar[{0.0, 0.0}], 16],
  "cigar_p1" -> N[cigar[{1.5, -0.25}], 16],
  "cigar_p2" -> N[cigar[{-3.2, 0.4, -0.15}], 16],

  "colville_min" -> N[colville[{1.0, 1.0, 1.0, 1.0}], 16],
  "colville_p1" -> N[colville[{0.5, -1.2, 2.3, -0.7}], 16],
  "colville_p2" -> N[colville[{-1.5, 2.0, -0.5, 3.1}], 16],

  "cosine_mixture_min" -> N[cosineMixture[{0.0, 0.0}], 16],
  "cosine_mixture_p1" -> N[cosineMixture[{0.35, -0.72}], 16],
  "cosine_mixture_p2" -> N[cosineMixture[{-0.18, 0.64, -0.45}], 16],

  "cross_in_tray_min" -> N[crossInTray[{1.3491, -1.3491}], 16],
  "cross_in_tray_p1" -> N[crossInTray[{2.7, -4.1}], 16],
  "cross_in_tray_p2" -> N[crossInTray[{-6.3, 1.9}], 16],

  "de_jong_step2_min" -> N[deJongStep2[{0.0, 0.0}], 16],
  "de_jong_step2_p1" -> N[deJongStep2[{1.25, -2.75}], 16],
  "de_jong_step2_p2" -> N[deJongStep2[{-4.1, 0.3, 3.8}], 16],

  "dejong_f5_foxholes_min" -> N[dejongF5Foxholes[{-32.0, -32.0}], 16],
  "dejong_f5_foxholes_p1" -> N[dejongF5Foxholes[{12.5, -24.3}], 16],
  "dejong_f5_foxholes_p2" -> N[dejongF5Foxholes[{-15.7, 31.8}], 16],

  "different_powers_min" -> N[differentPowers[{0.0, 0.0}], 16],
  "different_powers_p1" -> N[differentPowers[{0.4, -0.7}], 16],
  "different_powers_p2" -> N[differentPowers[{-0.25, 0.85, -0.5}], 16],

  "discus_min" -> N[discus[{0.0, 0.0}], 16],
  "discus_p1" -> N[discus[{0.25, -1.5}], 16],
  "discus_p2" -> N[discus[{-0.15, 3.2, -2.4}], 16],

  "dixons_price_min" -> N[dixonsPrice[{1.0, 1./Sqrt[2.]}], 16],
  "dixons_price_p1" -> N[dixonsPrice[{2.3, -1.4}], 16],
  "dixons_price_p2" -> N[dixonsPrice[{-0.8, 1.9, -2.5}], 16],

  "drop_wave_min" -> N[dropWave[{0.0, 0.0}], 16],
  "drop_wave_p1" -> N[dropWave[{1.1, -0.6}], 16],
  "drop_wave_p2" -> N[dropWave[{-2.4, 1.7}], 16],

  "easom_min" -> N[easom[{Pi, Pi}], 16],
  "easom_p1" -> N[easom[{2.7, 3.4}], 16],
  "easom_p2" -> N[easom[{2.5, 3.8}], 16],

  "eggholder_min" -> N[eggholder[{512.0, 404.2319}], 16],
  "eggholder_p1" -> N[eggholder[{123.4, -234.5}], 16],
  "eggholder_p2" -> N[eggholder[{-312.7, 89.2}], 16],

  "elliptic_min" -> N[elliptic[{0.0, 0.0}], 16],
  "elliptic_p1" -> N[elliptic[{1.3, -2.7}], 16],
  "elliptic_p2" -> N[elliptic[{-0.5, 1.8, -0.9}], 16],

  "epistatic_michalewicz_p1" -> N[epistaticMichalewicz[{1.7, 2.3}], 16],
  "epistatic_michalewicz_p2" -> N[epistaticMichalewicz[{0.8, 2.1, 1.4}], 16],

  "exponential_min" -> N[exponential[{0.0, 0.0}], 16],
  "exponential_p1" -> N[exponential[{0.35, -0.75}], 16],
  "exponential_p2" -> N[exponential[{-0.6, 0.25, 0.45}], 16],

  "forrester_2008_min" -> N[forrester2008[{0.757249}], 16],
  "forrester_2008_p1" -> N[forrester2008[{0.23}], 16],
  "forrester_2008_p2" -> N[forrester2008[{0.91}], 16],

  "freudenstein_roth_min" -> N[freudensteinRoth[{5.0, 4.0}], 16],
  "freudenstein_roth_p1" -> N[freudensteinRoth[{1.5, -2.3}], 16],
  "freudenstein_roth_p2" -> N[freudensteinRoth[{11.41, -0.8968}], 16],

  "goldstein_price_min" -> N[goldsteinPrice[{0.0, -1.0}], 16],
  "goldstein_price_p1" -> N[goldsteinPrice[{0.7, -0.4}], 16],
  "goldstein_price_p2" -> N[goldsteinPrice[{-1.2, 0.8}], 16],

  "gramacy_lee_2012_min" -> N[gramacyLee2012[{0.548563}], 16],
  "gramacy_lee_2012_p1" -> N[gramacyLee2012[{1.37}], 16],
  "gramacy_lee_2012_p2" -> N[gramacyLee2012[{2.15}], 16],
  "gramacy_lee_2012_zero" -> N[gramacyLee2012[{0.0}], 16],

  "gramacy_lee_function_p1" -> N[gramacyLeeFunction[{0.35}], 16],
  "gramacy_lee_function_p2" -> N[gramacyLeeFunction[{2.75}], 16],

  "griewank_min" -> N[griewank[{0.0, 0.0}], 16],
  "griewank_p1" -> N[griewank[{12.3, -45.6}], 16],
  "griewank_p2" -> N[griewank[{-3.1, 7.4, 2.8}], 16],

  "griewank2_min" -> N[griewank2[{0.0, 0.0}], 16],
  "griewank2_p1" -> N[griewank2[{12.3, -45.6}], 16],
  "griewank2_p2" -> N[griewank2[{-3.1, 7.4, 2.8}], 16],

  "happy_cat_min" -> N[happyCat[{-1.0, -1.0}], 16],
  "happy_cat_p1" -> N[happyCat[{0.7, -1.3}], 16],
  "happy_cat_p2" -> N[happyCat[{-0.4, 1.6, -0.8}], 16],

  "happycat_min" -> N[happycat[{-1.0, -1.0}], 16],
  "happycat_p1" -> N[happycat[{0.7, -1.3}], 16],
  "happycat_p2" -> N[happycat[{-0.4, 1.6, -0.8}], 16],

  "hartman_3d_min" -> N[hartman3d[{0.114614, 0.555649, 0.852547}], 16],
  "hartman_3d_p1" -> N[hartman3d[{0.25, 0.72, 0.41}], 16],
  "hartman_3d_p2" -> N[hartman3d[{0.83, 0.14, 0.67}], 16],

  "hartman_4d_min" -> N[hartman4d[{0.1873, 0.1936, 0.5576, 0.2647}], 16],
  "hartman_4d_p1" -> N[hartman4d[{0.35, 0.62, 0.18, 0.79}], 16],
  "hartman_4d_p2" -> N[hartman4d[{0.71, 0.24, 0.88, 0.43}], 16],

  "hartman_6d_min" -> N[hartman6d[{0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573}], 16],
  "hartman_6d_p1" -> N[hartman6d[{0.12, 0.34, 0.56, 0.78, 0.23, 0.45}], 16],
  "hartman_6d_p2" -> N[hartman6d[{0.87, 0.65, 0.43, 0.21, 0.54, 0.32}], 16],

  "himmelblau_min1" -> N[himmelblau[{3.0, 2.0}], 16],
  "himmelblau_p1" -> N[himmelblau[{1.2, -2.7}], 16],
  "himmelblau_p2" -> N[himmelblau[{-4.1, 0.9}], 16],

  "holder_table_min" -> N[holderTable[{8.05502, 9.66459}], 16],
  "holder_table_p1" -> N[holderTable[{3.4, -7.2}], 16],
  "holder_table_p2" -> N[holderTable[{-5.1, 2.8}], 16],

  "lampinen_simplified_p1" -> N[lampinenSimplified[{1.7, 3.4}], 16],
  "lampinen_simplified_p2" -> N[lampinenSimplified[{2.1, 0.8, 4.3, 1.5, 2.7, 0.6}], 16],

  "langermann_min" -> N[langermann[{2.00299219, 1.006096}], 16],
  "langermann_p1" -> N[langermann[{3.7, 4.2}], 16],
  "langermann_p2" -> N[langermann[{6.1, 1.8}], 16],

  "levi13_min" -> N[levi13[{1.0, 1.0}], 16],
  "levi13_p1" -> N[levi13[{0.3, -1.7}], 16],
  "levi13_p2" -> N[levi13[{2.4, 3.1}], 16],

  "levy_min" -> N[levy[{1.0, 1.0}], 16],
  "levy_p1" -> N[levy[{-2.3, 4.1}], 16],
  "levy_p2" -> N[levy[{3.2, -1.5, 0.6}], 16],

  "matyas_min" -> N[matyas[{0.0, 0.0}], 16],
  "matyas_p1" -> N[matyas[{2.7, -4.3}], 16],
  "matyas_p2" -> N[matyas[{-1.8, 6.4}], 16],

  "mccormick_min" -> N[mccormick[{-0.54719, -1.54719}], 16],
  "mccormick_p1" -> N[mccormick[{1.2, -0.8}], 16],
  "mccormick_p2" -> N[mccormick[{3.1, 2.4}], 16],

  "michalewicz_min" -> N[michalewicz[{2.20, 1.57}], 16],
  "michalewicz_p1" -> N[michalewicz[{1.3, 2.4}], 16],
  "michalewicz_p2" -> N[michalewicz[{0.7, 1.9, 2.6}], 16],

  "periodic_min" -> N[periodic[{0.0, 0.0}], 16],
  "periodic_p1" -> N[periodic[{1.4, -2.6}], 16],
  "periodic_p2" -> N[periodic[{-0.7, 3.2, 1.1}], 16],

  "perm_0_d_beta_min" -> N[perm0DBeta[{1.0, 0.5}], 16],
  "perm_0_d_beta_p1" -> N[perm0DBeta[{-0.7, 1.3}], 16],
  "perm_0_d_beta_p2" -> N[perm0DBeta[{0.6, -1.1, 0.4}], 16],

  "powell_min" -> N[powell[{0.0, 0.0, 0.0, 0.0}], 16],
  "powell_p1" -> N[powell[{1.2, -0.7, 2.5, -1.8}], 16],
  "powell_p2" -> N[powell[{-2.1, 3.4, -0.5, 4.2}], 16],

  "power_sum_min" -> N[powerSum[{1.0, 2.0, 2.0, 3.0}], 16],
  "power_sum_p1" -> N[powerSum[{0.5, 1.5, 2.5, 3.5}], 16],
  "power_sum_p2" -> N[powerSum[{1.2, 2.7, 0.8, 3.1}], 16],

  "qing_min" -> N[qing[{1.0, Sqrt[2.]}], 16],
  "qing_p1" -> N[qing[{2.3, -1.7}], 16],
  "qing_p2" -> N[qing[{-3.1, 2.4, -0.9}], 16],

  "quadratic_min" -> N[quadratic[{0.0, 0.0}], 16],
  "quadratic_p1" -> N[quadratic[{2.5, -3.7}], 16],
  "quadratic_p2" -> N[quadratic[{-1.2, 4.3, 0.8}], 16],

  "quartic_min" -> N[quartic[{0.0, 0.0}], 16],
  "quartic_p1" -> N[quartic[{0.6, -0.9}], 16],
  "quartic_p2" -> N[quartic[{-1.1, 0.4, 0.75}], 16],

  "rosenbrock_objective_min" -> N[rosenbrockObj[{1.0, 1.0}], 16],
  "rosenbrock_objective_p1" -> N[rosenbrockObj[{-1.2, 0.7}], 16],
  "rosenbrock_objective_p2" -> N[rosenbrockObj[{1.8, -0.9}], 16],

  "rotated_hyper_ellipsoid_min" -> N[rotatedHyperEllipsoid[{0.0, 0.0}], 16],
  "rotated_hyper_ellipsoid_p1" -> N[rotatedHyperEllipsoid[{12.5, -24.3}], 16],
  "rotated_hyper_ellipsoid_p2" -> N[rotatedHyperEllipsoid[{-5.1, 8.7, -3.2}], 16],

  "salomon_min" -> N[salomon[{0.0, 0.0}], 16],
  "salomon_p1" -> N[salomon[{1.3, -2.7}], 16],
  "salomon_p2" -> N[salomon[{-4.2, 0.8, 3.1}], 16],

  "salomon_corrected_min" -> N[salomonCorrected[{0.0, 0.0}], 16],
  "salomon_corrected_p1" -> N[salomonCorrected[{1.3, -2.7}], 16],
  "salomon_corrected_p2" -> N[salomonCorrected[{-4.2, 0.8, 3.1}], 16],

  "schaffer_n4_min" -> N[schafferN4[{0.0, 1.25313}], 16],
  "schaffer_n4_p1" -> N[schafferN4[{1.7, -2.3}], 16],
  "schaffer_n4_p2" -> N[schafferN4[{-3.5, 0.8}], 16],

  "schwefel_min" -> N[schwefel[{420.9687, 420.9687}], 16],
  "schwefel_p1" -> N[schwefel[{123.4, -234.5}], 16],
  "schwefel_p2" -> N[schwefel[{-312.0, 45.6, 178.9}], 16],

  "schwefel2_min" -> N[schwefel2[{0.0, 0.0}], 16],
  "schwefel2_p1" -> N[schwefel2[{1.7, -2.9}], 16],
  "schwefel2_p2" -> N[schwefel2[{-3.4, 5.1, -0.8}], 16],

  "sharp_ridge_min" -> N[sharpRidge[{0.0, 0.0}], 16],
  "sharp_ridge_p1" -> N[sharpRidge[{1.5, -2.3}], 16],
  "sharp_ridge_p2" -> N[sharpRidge[{-2.7, 0.8, -1.4}], 16],

  "shekel_min" -> N[shekel[{4.0, 4.0, 4.0, 4.0}], 16],
  "shekel_p1" -> N[shekel[{1.5, 2.7, 3.4, 4.8}], 16],
  "shekel_p2" -> N[shekel[{7.2, 3.1, 6.4, 2.9}], 16],

  "shubert_min" -> N[shubert[{-7.0835, 4.8580}], 16],
  "shubert_p1" -> N[shubert[{1.3, -2.7}], 16],
  "shubert_p2" -> N[shubert[{-4.5, 3.2}], 16],

  "six_hump_camel_min" -> N[sixHumpCamel[{0.0898, -0.7126}], 16],
  "six_hump_camel_p1" -> N[sixHumpCamel[{1.4, -0.9}], 16],
  "six_hump_camel_p2" -> N[sixHumpCamel[{-2.1, 1.3}], 16],

  "step_min" -> N[step[{0.0, 0.0}], 16],
  "step_p1" -> N[step[{1.25, -2.75}], 16],
  "step_p2" -> N[step[{-4.1, 0.3, 3.8}], 16],

  "styblinski_tang2_min" -> N[styblinskiTang2[{-2.903534, -2.903534}], 16],
  "styblinski_tang2_p1" -> N[styblinskiTang2[{1.3, -2.4}], 16],
  "styblinski_tang2_p2" -> N[styblinskiTang2[{-3.1, 0.7, 2.2}], 16],

  "sum_of_different_powers_min" -> N[sumOfDifferentPowers[{0.0, 0.0}], 16],
  "sum_of_different_powers_p1" -> N[sumOfDifferentPowers[{0.4, -0.7}], 16],
  "sum_of_different_powers_p2" -> N[sumOfDifferentPowers[{-0.25, 0.85, -0.5}], 16],

  "sum_squares_min" -> N[sumSquares[{0.0, 0.0}], 16],
  "sum_squares_p1" -> N[sumSquares[{2.3, -4.1}], 16],
  "sum_squares_p2" -> N[sumSquares[{-1.7, 3.2, -0.9}], 16],

  "tablet_min" -> N[tablet[{0.0, 0.0}], 16],
  "tablet_p1" -> N[tablet[{0.25, -1.5}], 16],
  "tablet_p2" -> N[tablet[{-0.15, 3.2, -2.4}], 16],

  "three_hump_camel_min" -> N[threeHumpCamel[{0.0, 0.0}], 16],
  "three_hump_camel_p1" -> N[threeHumpCamel[{1.4, -2.3}], 16],
  "three_hump_camel_p2" -> N[threeHumpCamel[{-3.1, 0.8}], 16],

  "trid_min" -> N[trid[{2.0, 2.0}], 16],
  "trid_p1" -> N[trid[{1.3, -2.7}], 16],
  "trid_p2" -> N[trid[{-1.5, 3.2, 2.4}], 16],

  "vincent_min" -> N[vincent[{7.70628, 7.70628}], 16],
  "vincent_p1" -> N[vincent[{1.3, 4.7}], 16],
  "vincent_p2" -> N[vincent[{0.6, 8.2, 3.4}], 16],

  "whitley_min" -> N[whitley[{1.0, 1.0}], 16],
  "whitley_p1" -> N[whitley[{0.4, -0.7}], 16],
  "whitley_p2" -> N[whitley[{-1.2, 1.8}], 16],

  "xin_she_yang_n2_min" -> N[xinSheYangN2[{0.0, 0.0}], 16],
  "xin_she_yang_n2_p1" -> N[xinSheYangN2[{1.3, -2.7}], 16],
  "xin_she_yang_n2_p2" -> N[xinSheYangN2[{-0.8, 3.4, -1.5}], 16],

  "zakharov_min" -> N[zakharov[{0.0, 0.0}], 16],
  "zakharov_p1" -> N[zakharov[{1.4, -2.3}], 16],
  "zakharov_p2" -> N[zakharov[{-0.7, 3.1, 1.8}], 16],

  "zakharov2_min" -> N[zakharov2[{0.0, 0.0}], 16],
  "zakharov2_p1" -> N[zakharov2[{1.4, -2.3}], 16],
  "zakharov2_p2" -> N[zakharov2[{-0.7, 3.1, 1.8}], 16],

  (* Constrained objectives & constraints (28 functions + g09_optimum) *)
  "binh_korn_weighted_p1" -> N[binhKornWeighted[{1.5, 2.0}], 16],
  "binh_korn_weighted_p2" -> N[binhKornWeighted[{4.2, 0.8}], 16],
  "binh_korn_c2_feas" -> N[binhKornC2[{1.5, 2.0}], 16],
  "binh_korn_c2_box" -> N[binhKornC2[{4.5, 0.5}], 16],
  "binh_korn_c2_infeas" -> N[binhKornC2[{7.5, -2.5}], 16],

  "g04_obj_min" -> N[g04Objective[{78.0, 33.0, 29.99525602, 45.0, 36.77581290}], 16],
  "g04_obj_p1" -> N[g04Objective[{85.0, 36.0, 32.0, 38.0, 31.0}], 16],
  "g04_obj_p2" -> N[g04Objective[{98.0, 42.0, 41.0, 29.0, 43.0}], 16],
  "g04_c1_feas" -> N[g04C1[{85.0, 37.0, 34.0, 36.0, 33.0}], 16],
  "g04_c1_infeas" -> N[g04C1[{102.0, 45.0, 27.0, 45.0, 45.0}], 16],
  "g04_c2_feas" -> N[g04C2[{85.0, 37.0, 34.0, 36.0, 33.0}], 16],
  "g04_c2_box" -> N[g04C2[{78.0, 33.0, 45.0, 27.0, 27.0}], 16],
  "g04_c2_infeas" -> N[g04C2[{0.0, 0.0, 1000.0, 0.0, 100.0}], 16],
  "g04_c3_feas" -> N[g04C3[{85.0, 37.0, 34.0, 36.0, 33.0}], 16],
  "g04_c3_infeas" -> N[g04C3[{102.0, 45.0, 45.0, 45.0, 45.0}], 16],
  "g04_c4_feas" -> N[g04C4[{85.0, 37.0, 34.0, 36.0, 33.0}], 16],
  "g04_c4_box" -> N[g04C4[{78.0, 33.0, 27.0, 27.0, 27.0}], 16],
  "g04_c4_infeas" -> N[g04C4[{0.0, 0.0, 0.0, 0.0, 0.0}], 16],
  "g04_c5_feas" -> N[g04C5[{85.0, 37.0, 34.0, 36.0, 33.0}], 16],
  "g04_c5_infeas" -> N[g04C5[{102.0, 45.0, 45.0, 45.0, 45.0}], 16],
  "g04_c6_feas" -> N[g04C6[{85.0, 37.0, 34.0, 36.0, 33.0}], 16],
  "g04_c6_infeas" -> N[g04C6[{78.0, 33.0, 27.0, 27.0, 27.0}], 16],

  "g06_obj_min" -> N[g06Objective[{14.095, 0.84296}], 16],
  "g06_obj_p1" -> N[g06Objective[{25.0, 10.0}], 16],
  "g06_obj_p2" -> N[g06Objective[{60.0, 45.0}], 16],
  "g06_c1_feas" -> N[g06C1[{15.0, 4.0}], 16],
  "g06_c1_infeas" -> N[g06C1[{13.0, 5.0}], 16],
  "g06_c2_feas" -> N[g06C2[{15.0, 4.0}], 16],
  "g06_c2_infeas" -> N[g06C2[{50.0, 50.0}], 16],

  "g08_obj_min" -> N[g08Objective[{1.2279713, 4.2453733}], 16],
  "g08_obj_p1" -> N[g08Objective[{1.35, 4.15}], 16],
  "g08_obj_p2" -> N[g08Objective[{2.4, 3.7}], 16],
  "g08_c1_feas" -> N[g08C1[{1.2279713, 4.2453733}], 16],
  "g08_c1_infeas" -> N[g08C1[{5.0, 1.0}], 16],
  "g08_c2_feas" -> N[g08C2[{1.2279713, 4.2453733}], 16],
  "g08_c2_infeas" -> N[g08C2[{1.0, 9.0}], 16],

  "g09_obj_min" -> N[g09Objective[g09Optimum], 16],
  "g09_obj_p1" -> N[g09Objective[{1.5, 2.5, -0.5, 3.5, 0.2, 1.2, 1.8}], 16],
  "g09_obj_p2" -> N[g09Objective[{-2.0, 4.0, 1.5, -3.0, 1.0, 2.5, -1.5}], 16],
  "g09_c1_feas" -> N[g09C1[{1.5, 1.5, 0.0, 3.0, -1.0, 0.5, 2.5}], 16],
  "g09_c1_infeas" -> N[g09C1[{5.0, 5.0, 5.0, 5.0, 5.0, 0.0, 0.0}], 16],
  "g09_c2_feas" -> N[g09C2[{1.5, 1.5, 0.0, 3.0, -1.0, 0.5, 2.5}], 16],
  "g09_c2_infeas" -> N[g09C2[{8.0, 8.0, 8.0, 8.0, -8.0, 0.0, 0.0}], 16],
  "g09_c3_feas" -> N[g09C3[{1.5, 1.5, 0.0, 3.0, -1.0, 0.5, 2.5}], 16],
  "g09_c3_infeas" -> N[g09C3[{9.0, 5.0, 0.0, 0.0, 0.0, 5.0, -5.0}], 16],
  "g09_c4_feas" -> N[g09C4[{1.5, 1.5, 0.0, 3.0, -1.0, 0.5, 2.5}], 16],
  "g09_c4_infeas" -> N[g09C4[{8.0, -8.0, 3.0, 0.0, 0.0, 5.0, -5.0}], 16],

  "g24_obj_min" -> N[g24Objective[{2.32952019, 3.17849307}], 16],
  "g24_obj_p1" -> N[g24Objective[{1.5, 2.5}], 16],
  "g24_obj_p2" -> N[g24Objective[{2.8, 3.6}], 16],
  "g24_c1_feas" -> N[g24C1[{2.0, 1.0}], 16],
  "g24_c1_infeas" -> N[g24C1[{0.5, 3.8}], 16],
  "g24_c2_feas" -> N[g24C2[{2.0, 1.0}], 16],
  "g24_c2_infeas" -> N[g24C2[{2.9, 3.9}], 16],

  "keanes_bump_obj_p1" -> N[keanesBumpObj[{1.2, 0.8}], 16],
  "keanes_bump_obj_p2" -> N[keanesBumpObj[{3.1, 2.4, 1.5, 0.9}], 16],
  "keanes_bump_obj_origin" -> N[keanesBumpObj[{0.0, 0.0}], 16],
  "keanes_bump_c1_feas" -> N[keanesBumpC1[{1.2, 0.8}], 16],
  "keanes_bump_c1_infeas" -> N[keanesBumpC1[{0.5, 0.8}], 16],
  "keanes_bump_c2_feas" -> N[keanesBumpC2[{1.2, 0.8}], 16],
  "keanes_bump_c2_infeas" -> N[keanesBumpC2[{9.0, 8.5}], 16],

  "mishras_bird_obj_min" -> N[mishrasBirdObj[{-3.1302468, -1.5821422}], 16],
  "mishras_bird_obj_p1" -> N[mishrasBirdObj[{-4.2, -2.7}], 16],
  "mishras_bird_obj_p2" -> N[mishrasBirdObj[{-1.5, -5.2}], 16],
  "mishras_bird_c_feas" -> N[mishrasBirdC[{-3.1302468, -1.5821422}], 16],
  "mishras_bird_c_infeas" -> N[mishrasBirdC[{-0.5, -0.5}], 16]
|>;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.test-functions.v1",
  "values" -> values
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
