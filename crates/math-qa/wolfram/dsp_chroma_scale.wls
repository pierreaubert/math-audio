(* math-qa case math-qa.dsp-chroma-scale.v1.
   Exact hz_to_octs, librosa-compatible chroma filterbank with Euclidean
   semitone wrapping (including sr=200 Hz where f1 < 0.0268 Hz), and
   scale-invariant chroma interval/triad features. *)

Off[General::munfl];

hzToOcts[f_, tuning_, bpo_] := Log[2, f / (440.0 * 2.0^(tuning / bpo) / 16.0)];

(* Exact chroma filterbank matching librosa.filters.chroma with norm=2, ctroct=5, octwidth=2, base_c=True *)
chromaFilter[sr_, nFft_, nChroma_, tuning_] := Module[
  {freqs, freqBins, binwidthBins, d, wts, octWeights, rolled, nonAliased},
  freqs = Table[k * N[sr] / nFft, {k, 0, nFft}];
  freqBins = Table[
    If[k == 0, 0.0, hzToOcts[freqs[[k + 1]], tuning, nChroma] * nChroma],
    {k, 0, nFft}
  ];
  freqBins[[1]] = freqBins[[2]] - 1.5 * nChroma;
  binwidthBins = Table[
    If[k <= nFft, Max[1.0, freqBins[[k + 1]] - freqBins[[k]]], 1.0],
    {k, 1, nFft + 1}
  ];
  d = Table[
    (Mod[freqBins[[j]] - (idx - 1) + 6.0, N[nChroma]] - 6.0) / binwidthBins[[j]],
    {idx, 1, nChroma}, {j, 1, nFft + 1}
  ];
  wts = Exp[-0.5 * (2.0 * d)^2];
  wts = Transpose[Table[
    Module[{col = wts[[All, j]], nrm},
      nrm = Sqrt[Total[col^2]];
      If[nrm < 10.0^-300, col, col / nrm]
    ],
    {j, 1, nFft + 1}
  ]];
  octWeights = Exp[-0.5 * ((freqBins / nChroma - 5.0) / 2.0)^2];
  wts = Table[wts[[r, j]] * octWeights[[j]], {r, 1, nChroma}, {j, 1, nFft + 1}];
  rolled = RotateLeft[wts, 3];
  nonAliased = 1 + Quotient[nFft, 2];
  rolled[[All, 1 ;; nonAliased]]
];

hannWin[n_] := Table[0.5 (1.0 - Cos[2.0 Pi i / n]), {i, 0, n - 1}];

templateList = {
  {0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}, {0, 6},
  {0, 4, 7}, {0, 3, 7}, {0, 3, 6}, {0, 4, 8}
};

chromaToFeatures[c_List] := Module[
  {cExp, raw, intCls, triCls, l2Int, l2Tri, normVec, l2IntN, l2TriN, ang, ratioN},
  cExp = Exp[15.0 * c];
  cExp = cExp / Max[Total[Abs[cExp]], 10.0^-4];
  raw = Table[
    Sum[
      Product[cExp[[Mod[bit + shift, 12] + 1]], {bit, tmpl}],
      {shift, 0, 11}
    ],
    {tmpl, templateList}
  ];
  intCls = raw[[1 ;; 6]];
  triCls = raw[[7 ;; 10]];
  l2Int = Sqrt[Total[intCls^2]];
  l2Tri = Sqrt[Total[triCls^2]];
  If[l2Int > 0.0, intCls = intCls / l2Int];
  If[l2Tri > 0.0, triCls = triCls / l2Tri];
  normVec = 2.0 * Join[intCls, triCls] - 1.0;
  l2IntN = Min[1.0, 2.0 * l2Int / 0.25 - 1.0];
  l2TriN = Min[1.0, 2.0 * l2Tri / 0.025 - 1.0];
  ang = ArcTan[l2Int + 10.0^-12, 20.0 * l2Tri];
  ratioN = 2.0 * ang / (Pi / 2.0) - 1.0;
  Join[normVec, {l2IntN, l2TriN, ratioN}]
];

dcChromaSr200 := Module[{nFft = 8192, w, spec, flt, c},
  w = hannWin[nFft];
  spec = Abs[Fourier[w, FourierParameters -> {1, -1}]]^2;
  spec = Take[spec, 1 + Quotient[nFft, 2]];
  flt = chromaFilter[200, nFft, 12, 0.0];
  c = flt . spec;
  c / Total[Abs[c]]
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-chroma-scale.v1",
  "octs_t0" -> N[hzToOcts[{27.5, 220.0, 261.6255653005986, 440.0, 880.0}, 0.0, 12], 16],
  "octs_t_half" -> N[hzToOcts[{440.0, 440.0 * 2.0^(0.5/12.0)}, 0.5, 12], 16],
  "dc_sr200_features" -> N[chromaToFeatures[dcChromaSr200], 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
