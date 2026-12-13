(* math-qa case math-qa.delaunay-bbox.v1.
   Delaunay::new documents that an unpaired trailing coordinate is
   retained but is not a point. For the complete pairs
   (0,0), (1,0), (0,1) the bounding-box squared diagonal is
   1^2 + 1^2 = 2 and the single triangle has area 1/2. *)

Off[General::munfl];
pts = {{0., 0.}, {1., 0.}, {0., 1.}};
dx = Max[pts[[All, 1]]] - Min[pts[[All, 1]]];
dy = Max[pts[[All, 2]]] - Min[pts[[All, 2]]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.delaunay-bbox.v1",
  "point_count" -> Length[pts],
  "bbox_scale_sq" -> N[dx^2 + dy^2, 16],
  "triangle_area" -> N[Area[Triangle[pts]], 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
