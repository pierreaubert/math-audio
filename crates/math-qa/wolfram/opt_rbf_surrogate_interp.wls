(* math-qa case math-qa.opt-rbf-surrogate-interp.v1.
   Exact augmented saddle-point linear system [[Phi, P], [P^T, 0]] [w; a] = [y; 0]
   for Cubic, Gaussian, and Multiquadric RBF kernels with linear polynomial tail,
   plus exact affine-tail reproduction. *)

Off[General::munfl];

xs = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {3/10, 7/10}, {4/5, 1/5}};
probes = {{1/2, 1/2}, {1/4, 3/5}, {3/4, 7/20}};
n = Length[xs];
dim = 2;

dist[a_, b_] := Sqrt[Total[(a - b)^2]];
pairDists = Sort[N[Flatten[Table[dist[xs[[i]], xs[[j]]], {i, 1, n}, {j, i + 1, n}]], 30]];
medianD = pairDists[[Quotient[Length[pairDists], 2] + 1]];
eps = 1 / medianD;

affineFn[{x0_, x1_}] := 5/2 - 5/4 x0 + 15/4 x1;
nonlinFn[{x0_, x1_}] := x0^2 + 1/2 x1^2 - 3/10 x0 x1 + 1;

affineYs = affineFn /@ xs;
affineProbeExact = affineFn /@ probes;
nonlinYs = nonlinFn /@ xs;

phi["cubic", r_] := r^3;
phi["gaussian", r_] := Exp[-(eps r)^2];
phi["multiquadric", r_] := Sqrt[1 + (eps r)^2];

solveRbf[kind_] := Module[{phiMat, pMat, zeroMat, sys, rhs, sol, w, a},
  phiMat = Table[N[phi[kind, dist[xs[[i]], xs[[j]]]], 30], {i, n}, {j, n}];
  pMat = Table[Prepend[N[xs[[i]], 30], 1], {i, n}];
  zeroMat = ConstantArray[0, {dim + 1, dim + 1}];
  sys = ArrayFlatten[{{phiMat, pMat}, {Transpose[pMat], zeroMat}}];
  rhs = Join[N[nonlinYs, 30], ConstantArray[0, dim + 1]];
  sol = LinearSolve[sys, rhs];
  w = sol[[1 ;; n]];
  a = sol[[n + 1 ;; n + dim + 1]];
  Table[
    N[a[[1]] + a[[2]] q[[1]] + a[[3]] q[[2]] +
      Sum[w[[i]] phi[kind, dist[q, xs[[i]]]], {i, n}], 16],
    {q, probes}
  ]
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-rbf-surrogate-interp.v1",
  "centers" -> N[xs, 16],
  "probes" -> N[probes, 16],
  "median_distance" -> N[medianD, 16],
  "epsilon" -> N[eps, 16],
  "affine_ys" -> N[affineYs, 16],
  "affine_probe_exact" -> N[affineProbeExact, 16],
  "affine_tolerance" -> 1.*^-10,
  "nonlinear_ys" -> N[nonlinYs, 16],
  "cubic_probe_exact" -> solveRbf["cubic"],
  "gaussian_probe_exact" -> solveRbf["gaussian"],
  "multiquadric_probe_exact" -> solveRbf["multiquadric"],
  "saddle_tolerance" -> 1.*^-6
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
