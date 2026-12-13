(* math-qa case math-qa.clarity-spectrum.v1.
   ISO 3382-1 clarity C50 and C80 for an exponential decay
   h(t) = Exp[-alpha (t - t0)] UnitStep[t - t0] with T60 = 0.5 s:
   C_te = 10 Log10[Integral[0..te] / Integral[te..Infinity]]
        = 10 Log10[10^(6 te / T60) - 1],
   which is strictly invariant to the leading delay t0. *)

Off[General::munfl];
t60 = 1/2;
alpha = 3 Log[10]/t60;
clarityExact[te_] := 10 Log10[Integrate[Exp[-2 alpha t], {t, 0, te}] / Integrate[Exp[-2 alpha t], {t, te, Infinity}]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.clarity-spectrum.v1",
  "t60_s" -> 0.5,
  "c50_db" -> N[clarityExact[50/1000], 16],
  "c80_db" -> N[clarityExact[80/1000], 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
