(* math-qa case math-qa.dsp-binaural-downmix.v1.
   ITU-R BS.775 stereo downmix coefficients and BS.1770-5 Annex 2 48-tap 4x
   polyphase true-peak impulse peak:
   - BS.775 centre & surround attenuation: a = 1 / Sqrt[2] (-3.0103 dB)
   - LFE excluded (0.0)
   - True-peak impulse max for 48-tap 4x polyphase FIR: 0.97216796875 *)

Off[General::munfl];
a = 1/Sqrt[2];
centerGainDb = N[20*Log[10, a], 16];

(* BS.1770-5 Annex 2 phase 0 & phase 3 peak tap = 0.97216796875 *)
firPhase0 = {
  -0.0083007812500, 0.0148925781250, -0.0266113281250, 0.0476074218750,
  -0.1022949218750, 0.9721679687500,  0.1373291015625, -0.0594482421875,
   0.0332031250000, -0.0196533203125, 0.0109863281250,  0.0017089843750
};
firPhase1 = {
  -0.0189208984375, 0.0330810546875, -0.0582275390625, 0.1015625000000,
  -0.2003173828125, 0.7797851562500,  0.4650878906250, -0.1665039062500,
   0.0891113281250, -0.0517578125000, 0.0292968750000, -0.0291748046875
};
impulseTruePeak = N[Max[Abs[Join[firPhase0, firPhase1]]], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-binaural-downmix.v1",
  "bs775_inv_sqrt2" -> N[a, 16],
  "center_gain_db" -> centerGainDb,
  "impulse_true_peak" -> impulseTruePeak
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
