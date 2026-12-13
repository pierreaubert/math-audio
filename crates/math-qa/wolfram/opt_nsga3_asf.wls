(* Oracle: Deb & Jain (2014) NSGA-III ASF extreme-point normalization,
   Das-Dennis reference-direction lattice, and ZDT1 analytical Pareto front.
   Case: math-qa.opt-nsga3-asf.v1 *)

Off[General::munfl];

(* Das-Dennis recursive generator for M objectives, H partitions *)
dasDennis[m_Integer, h_Integer] := Module[{parts},
  parts = Flatten[Permutations /@ IntegerPartitions[h + m, {m}], 1] - 1;
  Sort[N[parts / h, 16]]
];

refs3H4 = dasDennis[3, 4];
refs3H12Count = Binomial[3 + 12 - 1, 12];

(* Exact 3-objective scaled simplex front:
   f0 = 1 + 2 x0, f1 = 2 + 4 x1, f2 = 3 + 6 (1 - x0 - x1) for x0+x1 <= 1,
   with dominated outlier (1200, 3, 6.5) in S_t \ F_1.
   Ideal z_min = {1, 2, 3}, translated extreme points G = DiagonalMatrix[{2, 4, 6}],
   intercepts a = {2, 4, 6}. *)
zMin = {1, 2, 3};
fCorners = {{3, 2, 3}, {1, 6, 3}, {1, 2, 9}};
outlier = {1200, 3, 65/10};
st = Append[fCorners, outlier];

asf[f_, w_, z_] := Max[Table[(f[[k]] - z[[k]]) / w[[k]], {k, 1, Length[f]}]];
weights = Table[Table[If[k == i, 1, 10^-6], {k, 1, 3}], {i, 1, 3}];
extremeIdx = Table[First[Ordering[asf[#, weights[[i]], zMin] & /@ st, 1]], {i, 1, 3}];
G = Table[st[[extremeIdx[[i]]]] - zMin, {i, 1, 3}];
u = LinearSolve[G, {1, 1, 1}];
intercepts = 1 / u;

(* Check an interior front point (x0=0.7, x1=0.15 -> f=(2.4, 2.6, 3.9)) *)
probeRaw = {1 + 2*(7/10), 2 + 4*(15/100), 3 + 6*(1 - 7/10 - 15/100)};
probeNorm = (probeRaw - zMin) / intercepts;

(* Nearest reference direction in refs3H4 to probeNorm *)
perpDist[p_, r_] := Module[{rn = r.r},
  If[rn <= 0, Sqrt[p.p], Norm[p - (p.r / rn) * r]]
];
dists = perpDist[probeNorm, #] & /@ refs3H4;
nearestIdx = First[Ordering[dists, 1]];
nearestRef = refs3H4[[nearestIdx]];
nearestDist = dists[[nearestIdx]];

(* ZDT1 exact front: f2 = 1 - Sqrt[f1] *)
zdt1F1 = {0, 1/4, 1/2, 3/4, 1};
zdt1F2 = 1 - Sqrt[zdt1F1];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-nsga3-asf.v1",
  "das_dennis_3_4_count" -> Length[refs3H4],
  "das_dennis_3_12_count" -> refs3H12Count,
  "ideal" -> N[zMin, 16],
  "intercepts" -> N[intercepts, 16],
  "probe_raw" -> N[probeRaw, 16],
  "probe_norm" -> N[probeNorm, 16],
  "nearest_ref" -> N[nearestRef, 16],
  "nearest_perp_dist" -> N[nearestDist, 16],
  "zdt1_f1" -> N[zdt1F1, 16],
  "zdt1_f2" -> N[zdt1F2, 16]
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
