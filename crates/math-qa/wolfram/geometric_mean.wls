(* math-qa case math-qa.geometric-mean.v1.
   Exact geometric mean over large arrays (e.g. 2048 FFT bins) where
   naive product of mantissas overflows f32::MAX. *)

Off[General::munfl];
payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.geometric-mean.v1",
  "values" -> <|
    "const_1p5_2048" -> N[GeometricMean[ConstantArray[3/2, 2048]], 16],
    "const_1p99_1088" -> N[GeometricMean[ConstantArray[199/100, 1088]], 16],
    "const_1p5_16384" -> N[GeometricMean[ConstantArray[3/2, 16384]], 16],
    "alt_half_two_2048" -> N[GeometricMean[Flatten[ConstantArray[{1/2, 2}, 1024]]], 16],
    "geom_1_4_2048" -> N[GeometricMean[Flatten[ConstantArray[{1, 4}, 1024]]], 16]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
