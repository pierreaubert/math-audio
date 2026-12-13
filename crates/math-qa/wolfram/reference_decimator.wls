(* math-qa case math-qa.reference-decimator.v1.
   Exact 127-tap Blackman-windowed ideal lowpass FIR for M-times decimation
   with normalized cutoff fc = 0.45 / M:
     h[n] = (2 fc Sinc[2 Pi fc (n - half)]) w_Blackman[n], normalized to unit DC gain.
   Evaluates stopband attenuation at f_stop = 0.35 (M = 2) and f_stop = 0.25 (M = 4),
   plus passband gain at f_pass = 0.05. *)

Off[General::munfl];
taps = 127;
half = (taps - 1)/2;
refFir[m_] := Module[{fc = 45/(100 m), h},
  h = Table[
    With[{k = n - half, w = 42/100 - 1/2 Cos[2 Pi n/(taps - 1)] + 8/100 Cos[4 Pi n/(taps - 1)]},
      2 fc Sinc[2 Pi fc k] w
    ],
    {n, 0, taps - 1}
  ];
  h / Total[h]
];
magAt[h_, f_] := Abs[Total[h Exp[-I 2 Pi f Range[0, Length[h] - 1]]]];

h2 = refFir[2];
h4 = refFir[4];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.reference-decimator.v1",
  "values" -> <|
    "m2_pass_0p05" -> N[magAt[h2, 5/100], 16],
    "m2_stop_0p35" -> N[magAt[h2, 35/100], 16],
    "m4_pass_0p05" -> N[magAt[h4, 5/100], 16],
    "m4_stop_0p25" -> N[magAt[h4, 25/100], 16]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
