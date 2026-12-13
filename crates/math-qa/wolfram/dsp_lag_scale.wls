(* math-qa case math-qa.dsp-lag-scale.v1.
   Exact normalized cross-correlation lag estimation at tiny (1e-9 / 1e-8)
   signal scales where f64::EPSILON energy floors falsely rejected valid signals. *)

Off[General::munfl];

baseRef = Table[Sin[0.17 (k + 1.)] + 0.5 Cos[0.41 (k + 1.)], {k, 0, 31}];
baseLag = 7;
baseRec = Join[ConstantArray[0., baseLag], baseRef, ConstantArray[0., 9]];

shortRef = {1., -2., 3., -1.};
shortLag = 1;
shortRec = {0., 1., -2., 3., -1.};

exactLag[ref_, rec_] := Module[
  {nRef = Length[ref], nRec = Length[rec], shorter, minOverlap, bestLag = 0,
   bestNorm = -1., bestCorr = -1., lag, rStart, yStart, len, rSeg, ySeg,
   rEn, yEn, corr, norm},
  shorter = Min[nRef, nRec];
  minOverlap = Ceiling[3. shorter / 4.];
  Do[
    If[lag >= 0,
      rStart = 1; yStart = lag + 1; len = Min[nRef, nRec - lag],
      rStart = -lag + 1; yStart = 1; len = Min[nRef + lag, nRec]
    ];
    If[len >= minOverlap,
      rSeg = Take[ref, {rStart, rStart + len - 1}];
      ySeg = Take[rec, {yStart, yStart + len - 1}];
      rEn = Total[rSeg^2];
      yEn = Total[ySeg^2];
      corr = Abs[rSeg . ySeg];
      norm = Min[1., corr / Sqrt[rEn * yEn]];
      If[norm > bestNorm || (norm == bestNorm && corr > bestCorr),
        bestNorm = norm;
        bestCorr = corr;
        bestLag = lag;
      ];
    ],
    {lag, -(nRef - 1), nRec - 1}
  ];
  <|
    "reference" -> ref,
    "recorded" -> rec,
    "lag_samples" -> bestLag,
    "normalized_peak" -> bestNorm
  |>
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-lag-scale.v1",
  "both_tiny" -> exactLag[1.*^-9 * baseRef, 1.*^-9 * baseRec],
  "asymmetric_tiny" -> exactLag[baseRef, 1.*^-9 * baseRec],
  "short_tiny" -> exactLag[1.*^-8 * shortRef, 1.*^-8 * shortRec]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
