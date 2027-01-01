(* math-qa case math-qa.opt-ehvi-hypervolume.v1.
   Exact 2-D convex Schaffer Pareto hypervolume (5/6), exact 3-D unit-simplex
   Pareto hypervolume (1 - 1/6 = 5/6), and exact 3-D discrete box-decomposition
   hypervolume via inclusion-exclusion. *)

Off[General::munfl];

hv2dContinuous = Integrate[(1 - (1 - t)^2) * 2 t, {t, 0, 1}];
hv3dContinuous = 1 - Integrate[1, {x, 0, 1}, {y, 0, 1 - x}, {z, 0, 1 - x - y}];

pts3d = {{1/5, 1/2, 3/5}, {2/5, 1/5, 1/2}, {3/5, 2/5, 1/5}};
ref3d = {1, 1, 1};
boxVol[p_] := Times @@ MapThread[Max[0, #1 - #2] &, {ref3d, p}];
interPt[ps_] := Map[Max, Transpose[ps]];

hv3dDiscrete =
  boxVol[pts3d[[1]]] + boxVol[pts3d[[2]]] + boxVol[pts3d[[3]]] -
  boxVol[interPt[{pts3d[[1]], pts3d[[2]]}]] -
  boxVol[interPt[{pts3d[[1]], pts3d[[3]]}]] -
  boxVol[interPt[{pts3d[[2]], pts3d[[3]]}]] +
  boxVol[interPt[pts3d]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-ehvi-hypervolume.v1",
  "ref_2d" -> {1., 1.},
  "hv_2d_continuous_exact" -> N[hv2dContinuous, 16],
  "hv_2d_gap_tolerance" -> 0.12,
  "ref_3d" -> N[ref3d, 16],
  "hv_3d_continuous_exact" -> N[hv3dContinuous, 16],
  "hv_3d_gap_tolerance" -> 0.35,
  "discrete_3d_points" -> N[pts3d, 16],
  "discrete_3d_hv_exact" -> N[hv3dDiscrete, 16],
  "discrete_3d_tolerance" -> 1.*^-12
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
