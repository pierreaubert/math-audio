(* math-qa case math-qa.iir-kirkeby-overflow.v1.
   Kirkeby regularized inversion magnitude gain:
   G(r) = Clip[r / (r^2 + beta^2), {10^(-20/20), 10^(15/20)}]
   with beta = 1 / (2 * 10^(15/20)).
   As relative magnitude r = 10^(diff_dB / 20) -> Infinity (e.g. +10000 dB),
   Limit[G(r), r -> Infinity] = 10^(-20/20) = 0.1 (exact -20 dB cut limit).
   For finite off-target offsets (+20 dB, -15 dB, -30 dB), G(r) equals the exact
   clipped Kirkeby formula. *)

Off[General::munfl];
maxBoost = 10^(15/20);
maxCutInv = 10^(-20/20);
beta = 1/(2 maxBoost);
kirkebyMag[diffDb_] := Module[{r = 10^(diffDb/20)},
  Clip[r/(r^2 + beta^2), {maxCutInv, maxBoost}]
];

limitHuge = Limit[Clip[r/(r^2 + beta^2), {maxCutInv, maxBoost}], r -> Infinity];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.iir-kirkeby-overflow.v1",
  "huge_diff_db" -> 10000.,
  "expected_huge_center_tap" -> N[limitHuge, 16],
  "plus_20_db_center_tap" -> N[kirkebyMag[20], 16],
  "minus_15_db_center_tap" -> N[kirkebyMag[-15], 16],
  "minus_30_db_center_tap" -> N[kirkebyMag[-30], 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
