(* math-qa case math-qa.dsp-psycho-calibration.v1.
   Zwicker critical bandwidth, Bark excitation spreading, and band averaging:
   - CBW(f) = 25 + 75 * (1 + 1.4 * (f / 1000)^2)^0.69
   - Excitation spreading from source band z_s (fc = 1000 Hz, L = 80 dB):
       downward (z_t < z_s): 27 * (z_s - z_t) dB
       upward   (z_t > z_s): Max[5, 24 + 230/fc - 0.2*L] * (z_t - z_s) dB
   - Energy average in dB: 10 * Log10[Mean[10^(L_i / 10)]] *)

Off[General::munfl];
cbwFreqs = {0., 100., 1000., 4000., 10000., 20000.};
cbwVals = N[25 + 75*(1 + 14/10*(#/1000)^2)^(69/100) & /@ cbwFreqs, 16];

(* Excitation pattern from band index 8 (0-based, fc = 1000 Hz) at 80 dB *)
srcIdx = 8;
fcSrc = 1000.;
lvlSrc = 80.;
sUp = Max[5., 24. + 230./fcSrc - 0.2*lvlSrc];
sDown = 27.;
excBands = Table[
  With[{d = t - srcIdx},
    N[lvlSrc - If[d < 0, sDown*(-d), If[d > 0, sUp*d, 0.]], 16]
  ],
  {t, 0, 23}
];

(* Band energy average for band 8: {70, 76, 80} dB *)
bandAvg = N[10*Log[10, Mean[10^(#/10) & /@ {70, 76, 80}]], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-psycho-calibration.v1",
  "cbw_freqs" -> cbwFreqs,
  "cbw_vals" -> cbwVals,
  "excitation_1k_80db" -> excBands,
  "band8_avg_db" -> bandAvg
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
