(* math-qa case math-qa.filters-edge-cases.v1.
   Independent Wolfram oracle for odd-order bilinear-transformed Butterworth
   lowpass and highpass filters (orders 1, 3, 5) at fc = 1000 Hz, fs = 48000 Hz,
   evaluated at {0.25*fc, fc, 4*fc}. Guards against the odd-order 1st-order
   section regression (where 1st-order sections were previously mis-mapped to
   2nd-order biquads). *)

Off[General::munfl];

fs = 48000;
fc = 1000;
k = Tan[Pi * fc / fs];
freqs = {250, 1000, 4000};

bwProto[n_, s_] := 1 / Product[s - Exp[I * Pi * (2 * m + n - 1) / (2 * n)], {m, 1, n}];

evalLP[n_, f_] := Module[{z = Exp[I * 2 * Pi * f / fs], sn},
  sn = (1 - 1/z) / (k * (1 + 1/z));
  bwProto[n, sn]
];

evalHP[n_, f_] := Module[{z = Exp[I * 2 * Pi * f / fs], sn},
  sn = k * (1 + 1/z) / (1 - 1/z);
  bwProto[n, sn]
];

toPair[c_] := {N[Re[c], 16], N[Im[c], 16]};

entries = Flatten[Table[
  {
    <|"kind" -> "lp", "order" -> ord, "freq" -> f, "h" -> toPair[evalLP[ord, f]]|>,
    <|"kind" -> "hp", "order" -> ord, "freq" -> f, "h" -> toPair[evalHP[ord, f]]|>
  },
  {ord, {1, 3, 5}},
  {f, freqs}
]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.filters-edge-cases.v1",
  "sample_rate" -> fs,
  "cutoff_hz" -> fc,
  "entries" -> entries
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
