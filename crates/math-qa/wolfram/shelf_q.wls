(* math-qa case math-qa.shelf-q.v1.
   RBJ cookbook low/high shelf with Q specified:
   alpha = Sin[w0]/(2 Q), shelf term 2 Sqrt[A] alpha,
   A = 10^(dB/40). At Q = 1/Sqrt[2] this reduces to the S = 1
   shelf; for any other Q the transition steepness must follow Q. *)

Off[General::munfl];
sr = 48000.;
fc = 1000.;
gainDb = 6.;
freqs = {100., 500., 1000., 2000., 10000.};

shelfCoeffs[q_, high_] := Module[{a, w0, cs, alpha, t},
  a = N[10.^(gainDb/40.), 16];
  w0 = N[2 Pi fc/sr, 16];
  cs = Cos[w0];
  alpha = Sin[w0]/(2. q);
  t = 2. Sqrt[a] alpha;
  If[high,
    {a ((a + 1) + (a - 1) cs + t), -2 a ((a - 1) + (a + 1) cs),
     a ((a + 1) + (a - 1) cs - t), (a + 1) - (a - 1) cs + t,
     2 ((a - 1) - (a + 1) cs), (a + 1) - (a - 1) cs - t},
    {a ((a + 1) - (a - 1) cs + t), 2 a ((a - 1) - (a + 1) cs),
     a ((a + 1) - (a - 1) cs - t), (a + 1) + (a - 1) cs + t,
     -2 ((a - 1) + (a + 1) cs), (a + 1) + (a - 1) cs - t}
  ]
];
response[coeffs_, f_] := Module[{z = Exp[-I 2 Pi f/sr]},
  (coeffs[[1]] + coeffs[[2]] z + coeffs[[3]] z^2)/(coeffs[[4]] + coeffs[[5]] z + coeffs[[6]] z^2)
];
pairs[coeffs_] := ({N[Re[#], 16], N[Im[#], 16]} & /@ (response[coeffs, #] & /@ freqs));

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.shelf-q.v1",
  "freqs_hz" -> freqs,
  "lowshelf_q2" -> pairs[shelfCoeffs[2., False]],
  "lowshelf_q05" -> pairs[shelfCoeffs[0.5, False]],
  "highshelf_q2" -> pairs[shelfCoeffs[2., True]]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
