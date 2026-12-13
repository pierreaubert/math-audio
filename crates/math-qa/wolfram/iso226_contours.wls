(* math-qa case math-qa.iso226-contours.v1.
   ISO 226:2023 Table 1 & Formula (1) equal-loudness contours:
   L_f = (10/alpha_f) Log10[(4*10^-10)^(0.3 - alpha_f) * (10^(0.03 L_N) - 10^0.072)
         + 10^(alpha_f (T_f + L_U)/10)] - L_U.
   Reference at 1 kHz has alpha_r = 0.300, T_r = 2.4 dB, L_U = 0 dB. *)

Off[General::munfl];
iso226Spl[af_, lu_, tf_, ln_] :=
  (10/af) Log10[(4*10^-10)^(3/10 - af) (10^(3 ln/100) - 10^(72/1000)) + 10^(af (tf + lu)/10)] - lu;

(* {freq_hz, alpha_f, L_U_dB, T_f_dB, phon} from ISO 226:2023 Table 1 *)
cases = <|
  "hz20_20phon" -> {20., 635/1000, -315/10, 781/10, 20},
  "hz250_40phon" -> {250., 357/1000, -21/10, 114/10, 40},
  "hz1000_40phon" -> {1000., 300/1000, 0, 24/10, 40},
  "hz1000_80phon" -> {1000., 300/1000, 0, 24/10, 80},
  "hz4000_40phon" -> {4000., 289/1000, 10/10, -54/10, 40},
  "hz10000_40phon" -> {10000., 323/1000, -109/10, 139/10, 40},
  "hz12500_40phon" -> {12500., 354/1000, -35/10, 123/10, 40},
  "hz12500_80phon" -> {12500., 354/1000, -35/10, 123/10, 80}
|>;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.iso226-contours.v1",
  "values" -> Association[Table[
    With[{c = cases[k]},
      k -> N[iso226Spl[c[[2]], c[[3]], c[[4]], c[[5]]], 16]
    ],
    {k, Keys[cases]}
  ]]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
