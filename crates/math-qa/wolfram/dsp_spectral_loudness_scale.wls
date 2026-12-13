(* math-qa case math-qa.dsp-spectral-loudness-scale.v1.
   Exact Hann-windowed FFT spectral centroid, 95% rolloff, spectral flatness
   for a bin-centered cosine (bin k=64, N=512, sr=22050 Hz), and bliss-compatible
   loudness 10*Log10[rms] normalized to [-90, 0] -> [-1, 1]. *)

Off[General::munfl];

nFft = 512;
sr = 22050.0;
halfSr = sr / 2.0;
kBin = 64;

sig = Table[Cos[2.0 Pi kBin n / nFft], {n, 0, nFft - 1}];
hann = Table[0.5 (1.0 - Cos[2.0 Pi n / nFft]), {n, 0, nFft - 1}];
dft = Abs[Fourier[sig * hann, FourierParameters -> {1, -1}]][[1 ;; nFft / 2 + 1]];

sumMag = Total[dft];
weightedSum = Sum[(i - 1) * dft[[i]], {i, 1, Length[dft]}];
centroidFreq = (weightedSum / sumMag) * sr / nFft;

energy = Total[dft^2];
cumEnergy = Accumulate[dft^2];
rolloffBin = FirstPosition[cumEnergy, x_ /; x >= 0.95 * energy][[1]] - 1;
rolloffFreq = rolloffBin * sr / nFft;

(* Geometric mean over first 256 bins (multiple of 8) *)
geoBins = dft[[1 ;; 256]];
(* Exact flatness is ~0 for pure bin-centered Hann tone since bins != 63,64,65 are ~0 *)
flatness = GeometricMean[geoBins] / Mean[geoBins];

norm[v_, mn_, mx_] := 2.0 (v - mn) / (mx - mn) - 1.0;

(* Loudness: 10*Log10[rms] normalized from [-90, 0] -> [-1, 1] *)
loudNorm[rms_] := norm[10.0 * Log[10, Max[rms, 10.0^-9]], -90.0, 0.0];

(* Two-chunk signal: chunk 0 = constant 0.25, chunk 1 = constant 0.75 *)
rmsMean2 = Mean[{0.25, 0.75}];
rmsStd2 = Sqrt[((0.25 - rmsMean2)^2 + (0.75 - rmsMean2)^2) / 2.0];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-spectral-loudness-scale.v1",
  "centroid_norm" -> N[norm[centroidFreq, 0.0, halfSr], 16],
  "rolloff_norm" -> N[norm[rolloffFreq, 0.0, halfSr], 16],
  "flatness_norm" -> N[norm[flatness, 0.0, 1.0], 16],
  "loudness_const1_mean" -> N[loudNorm[1.0], 16],
  "loudness_const1_std" -> N[loudNorm[0.0], 16],
  "loudness_two_chunk_mean" -> N[loudNorm[rmsMean2], 16],
  "loudness_two_chunk_std" -> N[loudNorm[rmsStd2], 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
