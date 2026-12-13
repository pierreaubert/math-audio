(* math-qa case math-qa.analog-effects-edge.v1.
   Independent Wolfram oracle for TapeEqCurve::gain_db_at (exact log-frequency
   linear interpolation across extreme spans), PowerSupplySag, and SlewRateLimiter
   in crates/math-analog/src/effects.rs. *)

Off[General::munfl];

gainDbAt[points_, f_] := Catch[Module[{n = Length[points], p0, p1, ratio},
  If[n == 1 || f <= points[[1, 1]], Throw[N[points[[1, 2]], 16]]];
  Do[
    p0 = points[[k]];
    p1 = points[[k + 1]];
    If[f <= p1[[1]],
      ratio = Clip[(Log[SetPrecision[f, 40]] - Log[SetPrecision[p0[[1]], 40]]) /
                   (Log[SetPrecision[p1[[1]], 40]] - Log[SetPrecision[p0[[1]], 40]]), {0, 1}];
      Throw[N[Chop[p0[[2]] + ratio * (p1[[2]] - p0[[2]]), 10^-20], 16]];
    ],
    {k, 1, n - 1}
  ];
  Throw[N[points[[n, 2]], 16]]
]];

widePts = {{10^-25, -6}, {10^25, 6}};
wideFreqs = {10^-26, 10^-25, 10^-10, 1, 10^10, 10^25, 10^26};
wideExpected = gainDbAt[widePts, #] & /@ wideFreqs;

audioPts = {{20, 6}, {1000, -2}, {20000, 4}};
audioFreqs = {10, 20, 100, 500, 1000, 5000, 20000, 30000};
audioExpected = gainDbAt[audioPts, #] & /@ audioFreqs;

fs = 48000;
sagTimeMs = 20;
sagDepth = 8/10;
sagCoeff = Exp[-1 / (sagTimeMs * 1/1000 * fs)];
sagEnv = {0.0, 0.5, 1.0, 1.0, 0.25, 0.0};
sagOut = Module[{rail = SetPrecision[1, 30], out = {}, target},
  Do[
    target = Clip[1 - sagDepth * Clip[Abs[SetPrecision[e, 30]], {0, 1}], {0, 1}];
    rail = Clip[sagCoeff * rail + (1 - sagCoeff) * target, {0, 1}];
    AppendTo[out, N[rail, 16]];
    , {e, sagEnv}
  ];
  out
];

slewVPerUs = 1/100;
slewMaxDelta = slewVPerUs * 10^6 / fs;
slewIn = {0.0, 1.0, 1.0, -1.0, -1.0, 0.0};
slewOut = Module[{prev = SetPrecision[0, 30], out = {}, delta},
  Do[
    delta = Clip[SetPrecision[x, 30] - prev, {-slewMaxDelta, slewMaxDelta}];
    prev = prev + delta;
    AppendTo[out, N[prev, 16]];
    , {x, slewIn}
  ];
  out
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.analog-effects-edge.v1",
  "wide_eq" -> <|
    "freqs_str" -> {"1e-26", "1e-25", "1e-10", "1.0", "1e10", "1e25", "1e26"},
    "expected_db" -> wideExpected
  |>,
  "audio_eq" -> <|
    "freqs" -> audioFreqs,
    "expected_db" -> audioExpected
  |>,
  "sag" -> <|
    "sample_rate" -> fs,
    "time_ms" -> sagTimeMs,
    "depth" -> 0.8,
    "envelopes" -> sagEnv,
    "rails" -> sagOut
  |>,
  "slew" -> <|
    "sample_rate" -> fs,
    "v_per_us" -> 0.01,
    "inputs" -> slewIn,
    "outputs" -> slewOut
  |>
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
