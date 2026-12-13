(* math-qa case math-qa.convex-hull-3d.v1.
   Exact 3D convex hull volume and surface area via ConvexHullMesh on
   three near-coplanar / sliver point sets that expose non-convexity,
   pinched non-manifold horizons (+66.7% volume error), and dropped
   sliver faces (open hole, Euler characteristic 1 != 2). *)

Off[General::munfl];

ptsA = {
  {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1},
  {1, 1, 0}, {1, 1 - 10^-6, 10^-6}, {0, 1, 10^-4}
};
meshA = ConvexHullMesh[ptsA];

ptsB = Rationalize[{
  {0.5000000346435421, 0.4999999798805345, 1.0000000372991371},
  {1.0000000000038902, 1.4541849592414877*10^-11, -3.5556792197503253*10^-12},
  {0.9999999999963842, -1.6291578320706982*10^-10, 0.49999999984623944},
  {0.9999999999146242, 7.569819468726226*10^-11, 0.999999999921249},
  {0.9999999997693069, 0.4999999996526921, 0.9999999995717366},
  {0.9999999998060689, 0.9999999998463268, 0.4999999998447154},
  {0.9999999994161892, 1.0000000005399663, 0.9999999990187822}
}, 0];
meshB = ConvexHullMesh[ptsB];

ptsC = Rationalize[{
  {1.9636621916544405*10^-11, -3.350846299562477*10^-12, -1.3490262574196635*10^-11},
  {-2.109670017749408*10^-8, 1.000000041978833, -2.5042577125119557*10^-8},
  {0.4999999999773456, 1.4479501905193872*10^-12, 1.4794470428359733*10^-11},
  {1.000000000217926, -1.6985601059488708*10^-10, -2.854410805445258*10^-11},
  {0.9999999975521467, -8.125360786000927*10^-9, 0.4999999902935301},
  {1.0000000000705351, 0.9999999999234774, 0.4999999998950077},
  {0.9999999997467672, 1.000000000301663, 0.9999999997023032}
}, 0];
meshC = ConvexHullMesh[ptsC];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.convex-hull-3d.v1",
  "case_a_volume" -> N[Volume[meshA], 16],
  "case_a_area" -> N[Area[RegionBoundary[meshA]], 16],
  "case_b_volume" -> N[Volume[meshB], 16],
  "case_b_area" -> N[Area[RegionBoundary[meshB]], 16],
  "case_c_volume" -> N[Volume[meshC], 16],
  "case_c_area" -> N[Area[RegionBoundary[meshC]], 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
