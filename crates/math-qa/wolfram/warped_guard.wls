(* math-qa case math-qa.warped-guard.v1.
   The warped allpass A(z) = (z^-1 - l)/(1 - l z^-1) is stable only
   for |l| < 1. WarpedBiquad::new therefore maps non-finite lambda to
   0 and clamps to +-0.9999; update_params must apply the same map so
   a filter retuned by either path is the same filter. For the
   PeakMatched prototype the centre-frequency gain equals the
   requested dB gain exactly. *)

Off[General::munfl];
effectiveLambda[l_] := Max[-0.9999, Min[0.9999, l]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.warped-guard.v1",
  "lambda_inputs" -> {1., -2., 0.5},
  "lambda_effective" -> (N[effectiveLambda[#], 16] & /@ {1., -2., 0.5}),
  "peak_matched_fc_gain_db" -> 6.
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
