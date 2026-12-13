(* math-qa case math-qa.dsp-wav-buffer-short.v1.
   Verifies analyze_wav_buffer regimes against exact DFT references:
   1. Single-sample buffer (N=1) in single-FFT mode: amplitude 0.5 -> 20*Log10[0.5]
      and silence -> -200 dB floor, plus pink compensation +10*Log10[f/1000].
   2. Degenerate N=1,2 buffers under for_impulse_response and for_stationary:
      [1.0] -> 0 dB, [1.0, 1.0] -> 0 dB, [1.0, 0.0] -> 20*Log10[0.5].
   3. Short stationary two-tone signal (N=512 < 16384) with symmetric Hann window:
      peaks at 1500 Hz (-6.02 dB) and 6000 Hz (-12.04 dB), and Hann-suppressed
      mid-band level at 3000 Hz. *)

Off[General::munfl];

(* Part 1: N = 1 exact DFT and pink compensation *)
amp1 = 0.5;
dcDb = 20 Log10[amp1];
freqsPink = {100., 1000., 10000.};
pinkDb = Table[dcDb + 10 Log10[f/1000.], {f, freqsPink}];

(* Part 2: N = 1, 2 degenerate impulse-response and stationary cases *)
toDb[z_] := With[{m = Abs[z]}, If[m > 10^-10, 20 Log10[m], -200.]];
n1UnitDb = toDb[Mean[{1.0}]];
n2UnitDb = toDb[Mean[{1.0, 1.0}]];
n2HalfDb = toDb[Mean[{1.0, 0.0}]];

(* Part 3: N = 512 symmetric Hann DFT at 48 kHz *)
sr = 48000.;
n = 512;
w = Table[N[0.5 (1 - Cos[2 Pi i/(n - 1)]), 16], {i, 0, n - 1}];
wSum = Total[w];
sig = Table[
  N[0.5 Sin[2 Pi 1500. i/sr] + 0.25 Sin[2 Pi 6000. i/sr], 16],
  {i, 0, n - 1}
];
spec = Fourier[sig * w * (2./wSum), FourierParameters -> {1, -1}];

mag1500 = toDb[spec[[16 + 1]]];
mag3000 = toDb[spec[[32 + 1]]];
mag6000 = toDb[spec[[64 + 1]]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-wav-buffer-short.v1",
  "n1_amp" -> amp1,
  "n1_dc_db" -> N[dcDb, 16],
  "n1_silence_db" -> -200.,
  "n1_pink_freqs" -> freqsPink,
  "n1_pink_db" -> N[pinkDb, 16],
  "n1_unit_db" -> N[n1UnitDb, 16],
  "n2_unit_db" -> N[n2UnitDb, 16],
  "n2_half_db" -> N[n2HalfDb, 16],
  "short_sr" -> sr,
  "short_n" -> n,
  "short_freqs" -> {1500., 3000., 6000.},
  "short_mag_db" -> N[{mag1500, mag3000, mag6000}, 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
