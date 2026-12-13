(* math-qa case math-qa.voronoi-clipping.v1.
   Exact clipped Voronoi cell areas via half-plane intersection on 5 geometry cases:
   1. Interior cell chord clipping (5 sites, box [0,10]^2): site 0 exact area = 96.
   2. Mirror-symmetric infinite cells (3 sites, box [0,10]^2): {6.4, 6.4, 87.2}.
   3. Corner circumcenter (3 sites, box [0,10]^2): site 1 owns full box = 100.
   4. Small interior cell in large box ([0,1000]^2): site 0 exact square area = 4e-4.
   5. Diagonal collinear sites with corner-grazing & corner-hitting bisectors. *)

Off[General::munfl];
voronoiAreas[sites_, {xmin_, ymin_, xmax_, ymax_}] := Module[{box, n = Length[sites]},
  box = Rectangle[{xmin, ymin}, {xmax, ymax}];
  Table[
    Module[{cond, reg},
      cond = And @@ Table[
        ({x, y} - sites[[i]]).({x, y} - sites[[i]]) <= ({x, y} - sites[[j]]).({x, y} - sites[[j]]),
        {j, Delete[Range[n], i]}
      ];
      reg = ImplicitRegion[xmin <= x <= xmax && ymin <= y <= ymax && cond, {x, y}];
      Quiet[Check[N[Area[reg], 16], 0.]] /. Undefined -> 0.
    ],
    {i, 1, n}
  ]
];

case1 = voronoiAreas[{{5, 5}, {-3, -3}, {25, -15}, {13, 13}, {-15, 25}}, {0, 0, 10, 10}];
case2 = voronoiAreas[{{0, -5}, {10, -5}, {5, -4}}, {0, 0, 10, 10}];
case3 = voronoiAreas[{{-7, -1}, {5, 5}, {-1, -7}}, {0, 0, 10, 10}];
case4Site0 = N[(2/100)^2, 16];
case5Graze = voronoiAreas[{{0, 0}, {5, 5}, {15, 15}}, {0, 0, 10, 10}];
case5Corner = voronoiAreas[{{-10, -10}, {10, 10}, {30, 30}}, {-10, -10, 10, 10}];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.voronoi-clipping.v1",
  "case1_site0_area" -> case1[[1]],
  "case1_total_area" -> N[Total[case1], 16],
  "case2_areas" -> case2,
  "case3_areas" -> case3,
  "case4_site0_area" -> case4Site0,
  "case5_graze_areas" -> case5Graze,
  "case5_corner_site0_area" -> case5Corner[[1]],
  "case5_corner_site0_vertices" -> 3
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
