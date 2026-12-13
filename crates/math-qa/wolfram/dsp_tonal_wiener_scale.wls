(* math-qa case math-qa.dsp-tonal-wiener-scale.v1.
   Exact scale-invariant Wiener soft masks M_T = T^p / (T^p + P^p) across
   quiet (-120 dBFS), normal + large exponent, and hot + large exponent
   regimes where naive T^p underflows below 1e-10 or overflows to Inf/Inf=NaN. *)

Off[General::munfl];

wienerCase[id_, t_, pTrans_, power_] := Module[{tn, pn, mt, mp},
  (* Exact ratio via algebraic factorization *)
  mt = N[1 / (1 + (pTrans / t)^power), 16];
  mp = N[1 / (1 + (t / pTrans)^power), 16];
  <|
    "id" -> id,
    "tonal" -> N[t, 16],
    "transient" -> N[pTrans, 16],
    "mask_power" -> N[power, 16],
    "mask_tonal" -> mt,
    "mask_transient" -> mp
  |>
];

cases = {
  wienerCase["quiet_1e_6_p2", 10^-6, 10^-7, 2],
  wienerCase["normal_0_3_p20", 3/10, 3/100, 20],
  wienerCase["hot_10_p60", 10, 5, 60],
  wienerCase["hot_2_p200", 2, 3/2, 200]
};

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-tonal-wiener-scale.v1",
  "cases" -> cases
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
