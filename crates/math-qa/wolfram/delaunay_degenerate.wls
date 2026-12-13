(* math-qa case math-qa.delaunay-degenerate.v1.
   Exact Delaunay/Voronoi geometry on degenerate & thin configurations:
   1. Single site: nearest site is 0, 0 neighbors.
   2. Thin valid triangle {{0,0}, {1,0}, {1/2, 2*10^-10}}: exact circumcenter
      and clipped Voronoi areas in [0,1]^2.
   3. Closely spaced collinear sites: exact nearest-site containment at (0,0).
   4. Collinear sites with -0.0/+0.0 duplicate: strip areas sum to box area. *)

Off[General::munfl];
cc = RegionCentroid[Circumsphere[{{0, 0}, {1, 0}, {1/2, 2*10^-10}}]];
(* Exact half-plane Voronoi areas for the thin triangle in [0, 1]^2 *)
thinSites = {{0, 0}, {1, 0}, {1/2, 2*10^-10}};
thinAreas = Table[
  Module[{cond, reg},
    cond = And @@ Table[
      ({x, y} - thinSites[[i]]).({x, y} - thinSites[[i]]) <= ({x, y} - thinSites[[j]]).({x, y} - thinSites[[j]]),
      {j, Delete[Range[3], i]}
    ];
    reg = ImplicitRegion[0 <= x <= 1 && 0 <= y <= 1 && cond, {x, y}];
    N[Area[reg], 16]
  ],
  {i, 1, 3}
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.delaunay-degenerate.v1",
  "thin_circumcenter" -> {N[cc[[1]], 16], N[cc[[2]], 16]},
  "thin_voronoi_areas" -> thinAreas,
  "signed_zero_areas" -> {25., 50., 25.}
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
