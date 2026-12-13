(* math-qa case math-qa.analog-distortion.v1.
   Exact closed-form DFT/Parseval distortion metrics for:
   1. Nyquist-bin alias RMS & Parseval residual:
      x[n] = Cos[2 Pi 12000 n / 48000] + 0.5 (-1)^n, N = 8, fs = 48000.
      H2 = 24000 Hz is at Nyquist (one-sided factor 1, so RMS = 0.5, not 0.5/Sqrt[2]).
   2. Aliased harmonic landing on fundamental bin:
      x[n] = Sin[2 Pi 8000 n / 48000], N = 48, fs = 48000, max_order = 5.
      H5 = 40000 Hz folds to 8000 Hz (H1 bin); true alias_rms = 0, thd = 0, thd_plus_n = 0.
   3. High-amplitude scaling (1e20) linearity:
      x[n] = 10^20 (Cos[2 Pi 1000 n / 48000] + 0.1 Cos[2 Pi 2000 n / 48000]), N = 480, fs = 48000.
      True thd = 0.1, thd_plus_n = 0.1.
   4. High-order frequency folding bin selection at fs = 192000, N = 192000:
      f0 = 95999.328125 Hz (exact f32 representation of 95999.33), order = 127.
      Exact folded frequency and nearest FFT bin. *)

Off[General::munfl];

(* Case 1: Nyquist-bin H2 alias *)
fs1 = 48000;
n1 = 8;
x1 = Table[N[Cos[2 Pi 12000 n / fs1] + (1/2) (-1)^n, 30], {n, 0, n1 - 1}];
totalRms1 = Sqrt[Mean[x1^2]];
h1Amp1 = 1;
h1Rms1 = h1Amp1 / Sqrt[2];
nyquistRms1 = 1/2;
residualRms1 = Sqrt[totalRms1^2 - h1Rms1^2];
thdPlusN1 = residualRms1 / h1Rms1;

(* Case 2: Pure 8 kHz tone with max_order = 5 (H5 aliases onto H1) *)
aliasRms2 = 0;
thd2 = 0;
thdPlusN2 = 0;

(* Case 3: Huge scale 1e20 *)
thd3 = 1/10;
thdPlusN3 = 1/10;

(* Case 4: Exact f64 folding for high harmonic order *)
fs4 = 192000;
f0Exact = 95999 + 328125/1000000; (* 95999.328125 = float32(95999.33) *)
order4 = 127;
freq4 = order4 * f0Exact;
wrapped4 = Mod[freq4, fs4];
folded4 = If[wrapped4 <= fs4/2, wrapped4, fs4 - wrapped4];
bin4 = Round[folded4]; (* since N = fs4 = 192000, bin spacing = 1 Hz *)

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.analog-distortion.v1",
  "values" -> <|
    "case1_h1_amp" -> N[h1Amp1, 16],
    "case1_h2_amp" -> N[nyquistRms1, 16],
    "case1_alias_rms" -> N[nyquistRms1, 16],
    "case1_residual_rms" -> N[residualRms1, 16],
    "case1_thd_plus_n" -> N[thdPlusN1, 16],
    "case2_alias_rms" -> N[aliasRms2, 16],
    "case2_thd" -> N[thd2, 16],
    "case2_thd_plus_n" -> N[thdPlusN2, 16],
    "case3_thd" -> N[thd3, 16],
    "case3_thd_plus_n" -> N[thdPlusN3, 16],
    "case4_folded_hz" -> N[folded4, 16],
    "case4_bin" -> bin4
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
