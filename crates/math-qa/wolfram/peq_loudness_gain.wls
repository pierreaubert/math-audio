(* math-qa case math-qa.peq-loudness-gain.v1.
   Scale invariance of weighted loudness compensation:
   For any positive perceptual weights W_i and constant broadband gain G dB
   (|H(f_i)| = 10^(G/20)), the exact energy ratio is
     Sum[W_i^2 |H(f_i)|^2] / Sum[W_i^2] = 10^(G/10),
   so the compensating loudness gain is identically -G dB for any weighting
   ("k", "a", or unweighted). Dividing weighted energy change by N instead of
   Sum[W_i^2] breaks this identity and drives -6 dB K-weighted cuts to +60 dB. *)

Off[General::munfl];
compGain[gDb_, weights_] := Module[{r2 = 10^(gDb/10)},
  -10 Log10[Total[weights^2 r2] / Total[weights^2]]
];
(* Arbitrary non-unit positive weights verify exact identity *)
wK = {0.2, 0.8, 1.0, 1.58, 1.58};
wA = {0.01, 0.3, 1.0, 1.15, 0.4};

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.peq-loudness-gain.v1",
  "values" -> <|
    "cut_6db_k" -> N[compGain[-6, wK], 16],
    "cut_10db_k" -> N[compGain[-10, wK], 16],
    "cut_6db_a" -> N[compGain[-6, wA], 16],
    "boost_6db_k" -> N[compGain[6, wK], 16],
    "boost_6db_a" -> N[compGain[6, wA], 16]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
