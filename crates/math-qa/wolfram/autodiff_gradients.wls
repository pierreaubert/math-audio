(* math-qa case math-qa.autodiff-gradients.v1.
   Independent symbolic Wolfram oracle (using Mathematica D[...]) for
   analytical gradients in math-autodiff:
   1. Exact time-domain TDF-II biquad forward output and symbolic reverse-mode
      gradients w.r.t. x, [b0, b1, b2], [a1, a2], and [s1_init, s2_init].
   2. Exact damped frequency-domain Delay response H_k(tau) = gamma^tau *
      exp(-j * 2*pi*k*tau/nfft) and symbolic derivative dL/d(raw) under
      alias_decay_db = 20 dB. *)

Off[General::munfl];

(* 1. TDF-II Biquad symbolic forward + gradients *)
xVals = {0.5, -0.3, 0.8, -0.2, 0.1, 0.6, -0.7, 0.4};
gyVals = {0.2, -0.5, 0.3, 0.7, -0.4, 0.1, -0.6, 0.9};
gFinalVals = {0.35, -0.25};
coeffRules = {
  b0 -> 0.25, b1 -> 0.45, b2 -> 0.20,
  a1 -> -0.65, a2 -> 0.22,
  s10 -> 0.12, s20 -> -0.08
};
xSyms = Table[Symbol["xs" <> ToString[k]], {k, 1, Length[xVals]}];
xRules = Thread[xSyms -> xVals];
allRules = Join[coeffRules, xRules];

tdf2LossAndOut = Module[{s1 = s10, s2 = s20, ys = {}, yn},
  Do[
    yn = b0 * xSyms[[k]] + s1;
    s1 = b1 * xSyms[[k]] - a1 * yn + s2;
    s2 = b2 * xSyms[[k]] - a2 * yn;
    AppendTo[ys, yn];
    , {k, 1, Length[xVals]}
  ];
  {ys, {s1, s2}, Total[gyVals * ys] + gFinalVals[[1]] * s1 + gFinalVals[[2]] * s2}
];

tdf2Y = N[tdf2LossAndOut[[1]] /. allRules, 16];
tdf2Final = N[tdf2LossAndOut[[2]] /. allRules, 16];
lossExpr = tdf2LossAndOut[[3]];
gradX = N[Table[D[lossExpr, xSyms[[k]]] /. allRules, {k, 1, Length[xVals]}], 16];
gradB = N[{D[lossExpr, b0], D[lossExpr, b1], D[lossExpr, b2]} /. allRules, 16];
gradA = N[{D[lossExpr, a1], D[lossExpr, a2]} /. allRules, 16];
gradInit = N[{D[lossExpr, s10], D[lossExpr, s20]} /. allRules, 16];

(* 2. Damped Delay forward + symbolic dL/d(raw) *)
nfft = 16;
nBins = nfft/2 + 1;
tauMin = 0.5;
aliasDecayDb = 20.0;
rawVal = 1.3;
lnGamma = -aliasDecayDb * Log[10] / (20 * nfft);

tauExpr[r_] := tauMin + (Log[1 + Exp[r]] - Log[2]);
(* Input spectrum X_k and upstream gradient G_k (real, imag) *)
xSpecRe = Table[Cos[0.7 * k], {k, 0, nBins - 1}];
xSpecIm = Table[If[k == 0 || k == nBins - 1, 0., Sin[0.5 * k]], {k, 0, nBins - 1}];
gSpecRe = Table[Sin[0.9 * k + 0.2], {k, 0, nBins - 1}];
gSpecIm = Table[If[k == 0 || k == nBins - 1, 0., Cos[0.6 * k - 0.1]], {k, 0, nBins - 1}];

delayLoss[r_] := Module[{t = tauExpr[r], amp, ph, hr, hi, yr, yi},
  amp = Exp[lnGamma * t];
  Total[Table[
    ph = -2 * Pi * k * t / nfft;
    hr = amp * Cos[ph];
    hi = amp * Sin[ph];
    yr = hr * xSpecRe[[k + 1]] - hi * xSpecIm[[k + 1]];
    yi = hr * xSpecIm[[k + 1]] + hi * xSpecRe[[k + 1]];
    gSpecRe[[k + 1]] * yr + gSpecIm[[k + 1]] * yi,
    {k, 0, nBins - 1}
  ]]
];

delayOutBins = Module[{t = tauExpr[rawVal], amp, ph, hr, hi, yr, yi},
  amp = Exp[lnGamma * t];
  Table[
    ph = -2 * Pi * k * t / nfft;
    hr = amp * Cos[ph];
    hi = amp * Sin[ph];
    yr = hr * xSpecRe[[k + 1]] - hi * xSpecIm[[k + 1]];
    yi = hr * xSpecIm[[k + 1]] + hi * xSpecRe[[k + 1]];
    {N[yr, 16], N[yi, 16]},
    {k, 0, nBins - 1}
  ]
];

delayGradRaw = N[(D[delayLoss[r], r] /. r -> rawVal), 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.autodiff-gradients.v1",
  "tdf2" -> <|
    "x" -> xVals,
    "grad_y" -> gyVals,
    "grad_final_state" -> gFinalVals,
    "b" -> {0.25, 0.45, 0.20},
    "a" -> {-0.65, 0.22},
    "init_state" -> {0.12, -0.08},
    "y" -> tdf2Y,
    "final_state" -> tdf2Final,
    "grad_x" -> gradX,
    "grad_b" -> gradB,
    "grad_a" -> gradA,
    "grad_init_state" -> gradInit
  |>,
  "delay" -> <|
    "nfft" -> nfft,
    "tau_min" -> tauMin,
    "alias_decay_db" -> aliasDecayDb,
    "raw" -> rawVal,
    "x_re" -> N[xSpecRe, 16],
    "x_im" -> N[xSpecIm, 16],
    "g_re" -> N[gSpecRe, 16],
    "g_im" -> N[gSpecIm, 16],
    "y_bins" -> delayOutBins,
    "grad_raw" -> delayGradRaw
  |>
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
