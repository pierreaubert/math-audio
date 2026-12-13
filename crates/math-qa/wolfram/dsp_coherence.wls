(* math-qa case math-qa.dsp-coherence.v1.
   Closed-form magnitude-squared coherence across M realizations:
   gamma^2 = |Mean[H]|^2 / Mean[|H|^2], invariant to nonzero uniform scaling
   (10^-10, 10^-30, 10^20) and exact for partial phase spread. *)

msc[hs_] := Abs[Mean[hs]]^2 / Mean[Abs[hs]^2];

hLow1 = ConstantArray[10^-10 (3/5 + 4/5 I), 4];
hLow2 = ConstantArray[10^-30 (1 - 1/2 I), 4];
hHuge = ConstantArray[10^20 (3/10 + 4/10 I), 4];
hSpread = Exp[I {-30, -10, 10, 30} Degree];
hMixed = {1 + I, 1 - I, 2 + 0 I, 0 + 2 I, -1 + I, 1 + 2 I};

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-coherence.v1",
  "identical_1e_minus_10" -> N[msc[hLow1], 16],
  "identical_1e_minus_30" -> N[msc[hLow2], 16],
  "identical_1e_plus_20" -> N[msc[hHuge], 16],
  "phase_spread_30_10" -> N[msc[hSpread], 16],
  "mixed_six" -> N[msc[hMixed], 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
