(* math-qa case math-qa.dsp-replaygain-album.v1.
   ReplayGain 2.0 (-18 LUFS reference) and ITU-R BS.1770-4 two-pass gating:
   - E(L) = 10^((L + 0.691) / 10), L(E) = -0.691 + 10 * Log10(E)
   - Pass 1 absolute gate: E > E(-70 LUFS)
   - Pass 2 relative gate: E > Max[E(-70 LUFS), 0.1 * mean(Pass 1)]
   - ReplayGain = -18.0 - L(mean(Pass 2)) *)

Off[General::munfl];
refLufs = -18.0;
l2e[l_] := 10^((l + 691/1000)/10);
e2l[e_] := -691/1000 + 10*Log[10, e];
absGate = l2e[-70];

(* Case A: active blocks (-14 LUFS x2, -20 LUFS x2) mixed with sub-threshold (-80 LUFS, 0.0) *)
e14 = l2e[-14];
e20 = l2e[-20];
e80 = l2e[-80];
activeA = {e14, e14, e20, e20};
mean1A = Mean[activeA];
relGateA = Max[absGate, mean1A/10];
pass2A = Select[activeA, # > relGateA &];
gainA = N[refLufs - e2l[Mean[pass2A]], 16];

(* Case B: -14 LUFS x2 and -28 LUFS x2 -> Pass 1 mean is ~-16.84 LUFS, relGate ~-26.84 LUFS,
   so -28 LUFS blocks are excluded by Pass 2 and only -14 LUFS blocks survive *)
e28 = l2e[-28];
activeB = {e14, e14, e28, e28};
mean1B = Mean[activeB];
relGateB = Max[absGate, mean1B/10];
pass2B = Select[activeB, # > relGateB &];
gainB = N[refLufs - e2l[Mean[pass2B]], 16];

(* Case C: compute_album_gain weighted energy pool across 2 tracks *)
meanC = (3*e14 + 5*e20)/8;
gainC = N[refLufs - e2l[meanC], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-replaygain-album.v1",
  "e_minus14" -> N[e14, 16],
  "e_minus20" -> N[e20, 16],
  "e_minus28" -> N[e28, 16],
  "e_minus80" -> N[e80, 16],
  "abs_gate_energy" -> N[absGate, 16],
  "case_a_gain_db" -> gainA,
  "case_b_gain_db" -> gainB,
  "case_c_gain_db" -> gainC
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
