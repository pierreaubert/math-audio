(* math-qa case math-qa.dsp-xcorr-envelope-scale.v1.
   Exact FFT cross-correlation, Hilbert analytic envelope, normalized peak,
   and parabolic sub-sample refinement across tiny (1e-7, 1e-16), -90 dB,
   and huge (1e20) signal scales. *)

Off[General::munfl];

nProbe = 128;
nRec = 256;
sr = 48000;
fftSize = 2^Ceiling[Log2[nProbe + nRec]]; (* 512 *)

(* Hann-windowed wideband linear chirp (1.5 kHz .. 12 kHz) for a sharp main lobe *)
evalProbe[t_] := If[0. <= t <= (nProbe - 1.),
  With[{
    w = 0.5 (1. - Cos[2. Pi t / (nProbe - 1.)]),
    dur = (nProbe - 1.) / sr,
    ts = t / sr,
    f0 = 1500.,
    f1 = 12000.
  },
    w * Sin[2. Pi (f0 ts + 0.5 (f1 - f0) ts^2 / dur)]
  ],
  0.
];

baseProbe = Table[evalProbe[N[k]], {k, 0, nProbe - 1}];

makeRec[delay_, gain_] := Table[gain * evalProbe[N[k] - delay], {k, 0, nRec - 1}];

analyzePair[probe_, rec_] := Module[
  {pPad, rPad, pFft, rFft, xcorr, spec, ana, env, searchLen,
   peakIdx1, peakVal, overlap, pEnergy, rEnergy, normPeak,
   yPrev, yPeak, yNext, denom, peakRefined},
  pPad = PadRight[probe, fftSize, 0.];
  rPad = PadRight[rec, fftSize, 0.];
  pFft = Fourier[pPad, FourierParameters -> {1, -1}];
  rFft = Fourier[rPad, FourierParameters -> {1, -1}];
  xcorr = Re[InverseFourier[Conjugate[pFft] * rFft, FourierParameters -> {1, -1}]];
  (* Analytic signal via FFT Hilbert transform matching analytic_signal() *)
  spec = Fourier[xcorr, FourierParameters -> {1, -1}];
  ana = Table[
    Which[
      k == 1, spec[[1]],
      k <= fftSize/2, 2. * spec[[k]],
      k == fftSize/2 + 1, spec[[k]],
      True, 0.
    ],
    {k, 1, fftSize}
  ];
  env = Abs[InverseFourier[ana, FourierParameters -> {1, -1}]];
  searchLen = Min[Length[rec], Length[env]];
  peakIdx1 = Ordering[Take[env, searchLen], -1][[1]];
  peakVal = env[[peakIdx1]];
  overlap = Min[Length[probe], Length[rec] - (peakIdx1 - 1)];
  pEnergy = Total[Take[probe, overlap]^2];
  rEnergy = Total[Take[rec, {peakIdx1, peakIdx1 + overlap - 1}]^2];
  normPeak = Min[1., Max[0., peakVal / Sqrt[pEnergy * rEnergy]]];
  peakRefined = If[peakIdx1 > 1 && peakIdx1 < searchLen,
    yPrev = env[[peakIdx1 - 1]];
    yPeak = env[[peakIdx1]];
    yNext = env[[peakIdx1 + 1]];
    denom = 2. (yPrev - 2. yPeak + yNext);
    (peakIdx1 - 1.) + (yPrev - yNext) / denom,
    N[peakIdx1 - 1]
  ];
  <|
    "probe" -> probe,
    "recorded" -> rec,
    "peak_sample" -> peakIdx1 - 1,
    "peak_sample_refined" -> peakRefined,
    "peak_value" -> peakVal,
    "normalized_peak" -> normPeak,
    "arrival_ms" -> peakRefined / N[sr] * 1000.
  |>
];

tinyDelay = 37;
quietDelay = 53;
fracDelay = 41.35;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-xcorr-envelope-scale.v1",
  "sample_rate" -> sr,
  "tiny_integer" -> analyzePair[1.*^-7 * baseProbe, makeRec[N[tinyDelay], 1.*^-7]],
  "quiet_attenuated" -> analyzePair[0.5 * baseProbe, makeRec[N[quietDelay], 3.*^-5]],
  "tiny_fractional" -> analyzePair[1.*^-7 * baseProbe, makeRec[fracDelay, 1.*^-7]],
  "tiny_1e_16" -> analyzePair[1.*^-16 * baseProbe, makeRec[N[tinyDelay], 1.*^-16]],
  "huge_1e20" -> analyzePair[1.*^20 * baseProbe, makeRec[N[tinyDelay], 1.*^20]]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
