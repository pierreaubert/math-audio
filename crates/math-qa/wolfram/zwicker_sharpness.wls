(* Oracle: Fastl & Zwicker (Psychoacoustics: Facts and Models, 3rd ed., Ch. 9, Eq. 9.1)
   sharpness in acum from 24-band specific loudness N'(z), z = 1..24:
     g(z) = 1                     for z <= 16
     g(z) = 0.066 * Exp[0.171*z]  for z > 16
     S = 0.11 * Sum[N'(z) * g(z) * z, {z, 1, 24}] / Sum[N'(z), {z, 1, 24}] *)

gWeight[z_] := If[z <= 16, 1, (66/1000)*Exp[(171/1000)*z]];
weights = Table[N[gWeight[z], 16], {z, 1, 24}];
sharpnessVal[n_] := If[Total[n] <= 0, 0.0, N[(11/100)*Sum[n[[z]]*gWeight[z]*z, {z, 1, 24}]/Total[n], 16]];

cases = {
  {"tone_1khz_band9", ReplacePart[ConstantArray[0.0, 24], 9 -> 1.0]},
  {"band24_hf", ReplacePart[ConstantArray[0.0, 24], 24 -> 1.0]},
  {"flat_24bands", ConstantArray[1.0, 24]},
  {"quiet_hf_scale_inv", ReplacePart[ConstantArray[0.0, 24], 20 -> 1/10000]},
  {"hf_tilted", Table[N[z/24, 16], {z, 1, 24}]}
};

out = <|
  "case" -> "math-qa.zwicker-sharpness.v1",
  "weights" -> weights,
  "cases" -> Table[
    <|
      "id" -> c[[1]],
      "specific_loudness" -> N[c[[2]], 16],
      "sharpness_acum" -> sharpnessVal[c[[2]]]
    |>,
    {c, cases}
  ]
|>;

Print[ExportString[out, "RawJSON", "Compact" -> True]];
