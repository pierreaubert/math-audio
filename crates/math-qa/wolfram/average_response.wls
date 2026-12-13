(* math-qa case math-qa.average-response.v1.
   Log-frequency weighted average of a piecewise log-linear response:
   1. Constant 10 dB grid that includes DC (f = 0) must ignore DC and return 10 dB (never NaN).
   2. Slope M(f) = 10 Log2[f/100] sampled at {100, 1000, 10000} averaged over [100, 200]
      must interpolate at the clipped endpoint f = 200, giving exact mean 5 dB. *)

Off[General::munfl];
slopeAvg100to200 = Integrate[10 Log2[f/100]/f, {f, 100, 200}] / Log[200/100];
slopeAvg200to800 = Integrate[10 Log2[f/100]/f, {f, 200, 800}] / Log[800/200];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.average-response.v1",
  "values" -> <|
    "dc_flat_10db" -> 10.0,
    "slope_100_200_db" -> N[slopeAvg100to200, 16],
    "slope_200_800_db" -> N[slopeAvg200to800, 16]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
