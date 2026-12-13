(* math-qa case math-qa.voronoi-collinear.v1.
   For sites on a line the Voronoi cells clipped to a box are
   strips: perpendicular bisectors halfway between neighbours,
   extruded across the box. Areas are strip width times box
   height -- every site gets a cell, none is degenerate. *)

Off[General::munfl];
stripAreas[sites_, {xmin_, ymin_, xmax_, ymax_}] := Module[{xs, cuts},
  xs = Sort[sites[[All, 1]]];
  cuts = Join[{xmin}, Table[(xs[[i]] + xs[[i + 1]])/2., {i, Length[xs] - 1}], {xmax}];
  Table[(cuts[[i + 1]] - cuts[[i]]) (ymax - ymin), {i, Length[xs]}]
];

(* Diagonal sites: strip between parallel bisectors x + y = c,
   measured exactly with region intersection. A zero area means the
   site owns no cell inside the box (bisector at or outside a corner). *)
diagAreas[sites_, {xmin_, ymin_, xmax_, ymax_}] := Module[{rect, sums, cuts},
  rect = Rectangle[{xmin, ymin}, {xmax, ymax}];
  sums = Sort[Total /@ sites];
  cuts = Join[{xmin + ymin}, Table[(sums[[i]] + sums[[i + 1]])/2., {i, Length[sums] - 1}], {xmax + ymax}];
  Table[
    Module[{region = RegionIntersection[rect,
      ImplicitRegion[cuts[[i]] <= x + y <= cuts[[i + 1]], {x, y}]]},
      (* RegionMeasure of a point is 1 (counting measure); force the
         2D area, which is zero for lower-dimensional grazes. *)
      If[RegionDimension[region] == 2, RegionMeasure[region], 0.]],
    {i, Length[sums]}]
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.voronoi-collinear.v1",
  "areas3" -> (N[#, 16] & /@ stripAreas[{{0., 0.}, {1., 0.}, {2., 0.}}, {-1., -1., 3., 1.}]),
  "areas4" -> (N[#, 16] & /@ stripAreas[{{0., 0.}, {1., 0.}, {2., 0.}, {3., 0.}}, {-1., -1., 4., 1.}]),
  "areas_diag" -> (N[#, 16] & /@ diagAreas[{{0., 0.}, {1., 1.}, {2., 2.}}, {-1., -1., 3., 3.}]),
  "areas_corner_hit" -> (N[#, 16] & /@ diagAreas[{{-10., -10.}, {10., 10.}, {30., 30.}}, {-10., -10., 10., 10.}]),
  "areas_corner_graze" -> (N[#, 16] & /@ diagAreas[{{0., 0.}, {5., 5.}, {15., 15.}}, {0., 0., 10., 10.}])
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
