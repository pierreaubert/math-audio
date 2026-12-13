(* math-qa case math-qa.ad-recursion-wide-rect.v1
   Independent symbolic/high-precision Wolfram oracle for closed-loop
   rectangular wide-channel Recursion (n_in = 1, n_out = 17 > 16):
   Y[k] = (I - H_fb)^(-1) H_ff[k] X[k]
   with complex MIMO Delay feedforward (17 x 1) and coupled Gain feedback (17 x 17). *)

Off[General::munfl];

nfft = 4;
nBins = nfft/2 + 1;
nIn = 1;
nOut = 17;

rawVals = Table[0.2 + 0.11 * Mod[o, 7], {o, 0, nOut - 1}];
rawSyms = Table[Symbol["r" <> ToString[o]], {o, 0, nOut - 1}];
rawRules = Thread[rawSyms -> Rationalize[rawVals, 0]];

(* Coupled tridiagonal feedback matrix with spectral radius < 0.4 *)
fbVals = Table[
  If[r == c, 0.15 - 0.01 * Mod[r, 5],
    If[Abs[r - c] == 1, 0.06 * If[r > c, 1, -1], 0.0]],
  {r, 0, nOut - 1}, {c, 0, nOut - 1}
];
fbExact = Rationalize[fbVals, 0];

tauExpr[r_] := Log[1 + Exp[r]] - Log[2];

xVals = Table[{0.6 + 0.2 * k, If[k == 0 || k == nBins - 1, 0.0, -0.35 + 0.15 * k]}, {k, 0, nBins - 1}];
tVals = Table[
  Table[{0.25 * Cos[0.3 * o + 0.7 * k], 0.2 * Sin[0.4 * o - 0.5 * k]}, {o, 0, nOut - 1}],
  {k, 0, nBins - 1}
];

aHP = N[Inverse[IdentityMatrix[nOut] - fbExact], 50];

(* Forward closed-loop output at 50-digit precision *)
yNum = Table[
  Module[{
    hFf = Table[
      Module[{tau = N[tauExpr[Rationalize[rawVals[[o + 1]], 0]], 50], ph},
        ph = -2 * Pi * k * tau / nfft;
        Cos[ph] + I * Sin[ph]
      ],
      {o, 0, nOut - 1}
    ],
    xC = N[Rationalize[xVals[[k + 1, 1]], 0] + I * Rationalize[xVals[[k + 1, 2]], 0], 50]
  },
    (aHP . hFf) * xC
  ],
  {k, 0, nBins - 1}
];

(* MSE loss as a function of rawSyms with high-precision A *)
lossExprFf = Total[Table[
  Module[{
    hFfRe, hFfIm, yRe, yIm,
    xr = N[Rationalize[xVals[[k + 1, 1]], 0], 50],
    xi = N[Rationalize[xVals[[k + 1, 2]], 0], 50]
  },
    hFfRe = Table[Cos[-2 * Pi * k * tauExpr[rawSyms[[o + 1]]] / nfft], {o, 0, nOut - 1}];
    hFfIm = Table[Sin[-2 * Pi * k * tauExpr[rawSyms[[o + 1]]] / nfft], {o, 0, nOut - 1}];
    yRe = (aHP . hFfRe) * xr - (aHP . hFfIm) * xi;
    yIm = (aHP . hFfRe) * xi + (aHP . hFfIm) * xr;
    Total[Table[
      (yRe[[o + 1]] - N[Rationalize[tVals[[k + 1, o + 1, 1]], 0], 50])^2 +
      (yIm[[o + 1]] - N[Rationalize[tVals[[k + 1, o + 1, 2]], 0], 50])^2,
      {o, 0, nOut - 1}
    ]]
  ],
  {k, 0, nBins - 1}
]];

gradFf = N[Table[D[lossExprFf, rawSyms[[o + 1]]] /. rawRules, {o, 0, nOut - 1}], 16];

(* Exact implicit adjoint gradient for H_fb: dL/d(fb_{r,c}) = Re(Sum_k (A^T * 2*(Y-T))[r] * conj(Y[c])) *)
gradFb = Table[
  Module[{sum = 0},
    Do[
      Module[{
        tVec = Table[N[Rationalize[tVals[[k + 1, o + 1, 1]], 0] + I * Rationalize[tVals[[k + 1, o + 1, 2]], 0], 50], {o, 0, nOut - 1}],
        yVec = yNum[[k + 1]],
        gVec, aHg, yConj
      },
        gVec = 2 * (yVec - tVec);
        aHg = Transpose[aHP] . gVec;
        yConj = Conjugate[yVec];
        sum += Re[aHg[[r + 1]] * yConj[[c + 1]]]
      ],
      {k, 0, nBins - 1}
    ];
    N[sum, 16]
  ],
  {r, 0, nOut - 1}, {c, 0, nOut - 1}
];

(* Independent 50-digit central difference cross-check on fb[[1,1]] and fb[[1,2]] *)
epsHP = 10^-20;
fdCheck[rIdx_, cIdx_] := Module[{fbP, fbM, aP, aM, lossFn},
  lossFn[aMat_] := Total[Table[
    Module[{
      hFf = Table[
        Module[{tau = N[tauExpr[Rationalize[rawVals[[o + 1]], 0]], 50], ph},
          ph = -2 * Pi * k * tau / nfft;
          Cos[ph] + I * Sin[ph]
        ],
        {o, 0, nOut - 1}
      ],
      xC = N[Rationalize[xVals[[k + 1, 1]], 0] + I * Rationalize[xVals[[k + 1, 2]], 0], 50],
      tVec = Table[N[Rationalize[tVals[[k + 1, o + 1, 1]], 0] + I * Rationalize[tVals[[k + 1, o + 1, 2]], 0], 50], {o, 0, nOut - 1}],
      yVec
    },
      yVec = (aMat . hFf) * xC;
      Total[Abs[yVec - tVec]^2]
    ],
    {k, 0, nBins - 1}
  ]];
  fbP = fbExact; fbP[[rIdx, cIdx]] += epsHP;
  fbM = fbExact; fbM[[rIdx, cIdx]] -= epsHP;
  aP = N[Inverse[IdentityMatrix[nOut] - fbP], 50];
  aM = N[Inverse[IdentityMatrix[nOut] - fbM], 50];
  N[(lossFn[aP] - lossFn[aM]) / (2 * epsHP), 16]
];

If[Abs[fdCheck[1, 1] - gradFb[[1, 1]]] > 10^-12 || Abs[fdCheck[1, 2] - gradFb[[1, 2]]] > 10^-12,
  Print["ERROR: feedback gradient cross-check mismatch"]; Exit[1]
];

yBinsJson = Table[
  Table[{N[Re[yNum[[k + 1, o + 1]]], 16], N[Im[yNum[[k + 1, o + 1]]], 16]}, {o, 0, nOut - 1}],
  {k, 0, nBins - 1}
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-recursion-wide-rect.v1",
  "nfft" -> nfft,
  "n_in" -> nIn,
  "n_out" -> nOut,
  "ff_raw" -> N[rawVals, 16],
  "fb" -> N[fbVals, 16],
  "x" -> N[xVals, 16],
  "target" -> N[tVals, 16],
  "y_bins" -> yBinsJson,
  "grad_ff" -> gradFf,
  "grad_fb" -> gradFb
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
