(* math-qa case math-qa.ad-recursion-2x2-scale.v1
   Independent symbolic Wolfram oracle (using exact Mathematica rational/50-digit
   arithmetic and D[...]) for 2x2 Recursion with high-Q near-unit feedback
   (I - H_fb ~ 1e-10 * I, condition number ~ 1.0):
   Y[k] = (I - H_fb)^(-1) H_ff[k] X[k]. *)

Off[General::munfl];

nfft = 4;
nBins = nfft/2 + 1;
nIn = 2;
nOut = 2;

rawVals = {{0.3, 0.25}, {0.5, 0.1}};
rawSyms = {{r00, r01}, {r10, r11}};
rawRules = {r00 -> 3/10, r01 -> 1/4, r10 -> 1/2, r11 -> 1/10};

(* I - H_fb = {{10^-10, -2*10^-11}, {10^-11, 10^-10}}, well-conditioned (cond ~ 1.04) *)
fbExact = {{1 - 10^-10, 2*10^-11}, {-10^-11, 1 - 10^-10}};
fbSyms = {{fb00, fb01}, {fb10, fb11}};
fbRules = {
  fb00 -> fbExact[[1, 1]], fb01 -> fbExact[[1, 2]],
  fb10 -> fbExact[[2, 1]], fb11 -> fbExact[[2, 2]]
};

tauExpr[r_] := Log[1 + Exp[r]] - Log[2];

xExact = Table[
  Table[{Rationalize[0.4 + 0.15 * k - 0.1 * i, 0], If[k == 0 || k == nBins - 1, 0, Rationalize[0.25 * (i + 1) - 0.1 * k, 0]]}, {i, 0, nIn - 1}],
  {k, 0, nBins - 1}
];
tExact = Table[
  Table[{Rationalize[10^9 * (0.2 + 0.3 * o), 0], Rationalize[10^9 * (-0.1 + 0.15 * k), 0]}, {o, 0, nOut - 1}],
  {k, 0, nBins - 1}
];

aExact = Inverse[IdentityMatrix[2] - fbExact];

yExact = Table[
  Module[{
    hFf = Table[
      Module[{tau = tauExpr[rawVals[[o + 1, i + 1]]]},
        Exp[-I * 2 * Pi * k * tau / nfft]
      ],
      {o, 0, nOut - 1}, {i, 0, nIn - 1}
    ],
    xVec = Table[xExact[[k + 1, i + 1, 1]] + I * xExact[[k + 1, i + 1, 2]], {i, 0, nIn - 1}]
  },
    aExact . hFf . xVec
  ],
  {k, 0, nBins - 1}
];

lossExpr = Total[Table[
  Module[{
    aSym = Inverse[IdentityMatrix[2] - fbSyms],
    hFfRe, hFfIm, xRe, xIm, hxRe, hxIm, yRe, yIm
  },
    hFfRe = Table[Cos[-2 * Pi * k * tauExpr[rawSyms[[o + 1, i + 1]]] / nfft], {o, 0, nOut - 1}, {i, 0, nIn - 1}];
    hFfIm = Table[Sin[-2 * Pi * k * tauExpr[rawSyms[[o + 1, i + 1]]] / nfft], {o, 0, nOut - 1}, {i, 0, nIn - 1}];
    xRe = Table[xExact[[k + 1, i + 1, 1]], {i, 0, nIn - 1}];
    xIm = Table[xExact[[k + 1, i + 1, 2]], {i, 0, nIn - 1}];
    hxRe = hFfRe . xRe - hFfIm . xIm;
    hxIm = hFfRe . xIm + hFfIm . xRe;
    yRe = aSym . hxRe;
    yIm = aSym . hxIm;
    Total[Table[
      (yRe[[o + 1]] - tExact[[k + 1, o + 1, 1]])^2 + (yIm[[o + 1]] - tExact[[k + 1, o + 1, 2]])^2,
      {o, 0, nOut - 1}
    ]]
  ],
  {k, 0, nBins - 1}
]];

allRules = Join[rawRules, fbRules];
gradFf = Table[N[D[lossExpr, rawSyms[[o + 1, i + 1]]] /. allRules, 16], {o, 0, nOut - 1}, {i, 0, nIn - 1}];
gradFb = Table[N[D[lossExpr, fbSyms[[r + 1, c + 1]]] /. allRules, 16], {r, 0, nOut - 1}, {c, 0, nOut - 1}];

yBinsJson = Table[
  Table[{N[Re[yExact[[k + 1, o + 1]]], 16], N[Im[yExact[[k + 1, o + 1]]], 16]}, {o, 0, nOut - 1}],
  {k, 0, nBins - 1}
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-recursion-2x2-scale.v1",
  "nfft" -> nfft,
  "n_in" -> nIn,
  "n_out" -> nOut,
  "ff_raw" -> N[rawVals, 16],
  "fb" -> N[fbExact, 16],
  "x" -> N[xExact, 16],
  "target" -> N[tExact, 16],
  "y_bins" -> yBinsJson,
  "grad_ff" -> gradFf,
  "grad_fb" -> gradFb
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
