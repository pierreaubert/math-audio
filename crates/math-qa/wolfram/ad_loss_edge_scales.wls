(* math-qa case math-qa.ad-loss-edge-scales.v1.
   Exact closed-form reference for math-autodiff::loss edge-scale & 0-D fixes:
   1. spectral_convergence_loss & backward at tiny (1e-25) and huge (1e20) f32 scales.
   2. magnitude_mse_loss_backward at tiny pred (1e-35) vs large target (1e6).
   3. multi_scale_spectral_loss & backward on a 0-D (1-element) tensor.
   4. weighted_mse_loss & backward with huge (2e38) and subnormal (1e-40) weights. *)

Off[General::munfl];

cNorm[re_, im_] := Sqrt[re^2 + im^2];

(* 1a. Spectral convergence tiny scale *)
pTiny = {{1*^-25, 0}, {0, 3*^-25}};
tTiny = {{4*^-25, 0}, {0, 0}};
epsTiny = 1*^-30;
pTinyMag = cNorm @@@ pTiny;
tTinyMag = cNorm @@@ tTiny;
numTiny = Sqrt[Total[(pTinyMag - tTinyMag)^2]];
denTiny = Max[Sqrt[Total[tTinyMag^2]], epsTiny];
scTinyLoss = N[numTiny / denTiny, 16];
scTinyGrad = N[Table[
  If[pTinyMag[[i]] > 0,
    (pTiny[[i]] / pTinyMag[[i]]) * ((pTinyMag[[i]] - tTinyMag[[i]]) / numTiny) / denTiny,
    {0, 0}
  ], {i, 1, Length[pTiny]}], 16];

(* 1b. Spectral convergence huge scale *)
pHuge = {{1*^20, 0}, {0, 2*^20}};
tHuge = {{3*^20, 0}, {4*^20, 0}};
epsHuge = 1*^-8;
pHugeMag = cNorm @@@ pHuge;
tHugeMag = cNorm @@@ tHuge;
numHuge = Sqrt[Total[(pHugeMag - tHugeMag)^2]];
denHuge = Max[Sqrt[Total[tHugeMag^2]], epsHuge];
scHugeLoss = N[numHuge / denHuge, 16];
scHugeGrad = N[Table[
  If[pHugeMag[[i]] > 0,
    (pHuge[[i]] / pHugeMag[[i]]) * ((pHugeMag[[i]] - tHugeMag[[i]]) / numHuge) / denHuge,
    {0, 0}
  ], {i, 1, Length[pHuge]}], 16];

(* 2. Magnitude MSE backward: tiny pred (1e-35) vs large target (1e6) *)
pAsym = {{1*^-35, 0}, {0, 1*^-35}};
tAsym = {{1*^6, 0}, {2*^6, 0}};
pAsymMag = cNorm @@@ pAsym;
tAsymMag = cNorm @@@ tAsym;
nAsym = Length[pAsym];
magMseGrad = N[Table[
  (2 / nAsym) * (pAsymMag[[i]] - tAsymMag[[i]]) * (pAsym[[i]] / pAsymMag[[i]]),
  {i, 1, nAsym}
], 16];

(* 3. Multi-scale spectral loss on 0-D (1-element) tensor *)
p0d = {3, 4};
t0d = {1, 0};
p0dMag = Sqrt[p0d[[1]]^2 + p0d[[2]]^2];
t0dMag = Sqrt[t0d[[1]]^2 + t0d[[2]]^2];
ms0dLoss = N[(p0dMag - t0dMag)^2, 16];
ms0dGrad = N[2 * (p0dMag - t0dMag) * (p0d / p0dMag), 16];

(* 4. Weighted MSE with equal extreme weights (huge 2e38 or subnormal 1e-40 -> normalized {1/2, 1/2}) *)
pW = {{3, 0}, {1, 2}};
tW = {{1, 0}, {1, 0}};
wNorm = {1/2, 1/2};
wMseLoss = N[Total[Table[wNorm[[i]] * ((pW[[i, 1]] - tW[[i, 1]])^2 + (pW[[i, 2]] - tW[[i, 2]])^2), {i, 1, 2}]], 16];
wMseGrad = N[Table[2 * wNorm[[i]] * (pW[[i]] - tW[[i]]), {i, 1, 2}], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-loss-edge-scales.v1",
  "sc_tiny" -> <|
    "loss" -> scTinyLoss,
    "grad" -> scTinyGrad
  |>,
  "sc_huge" -> <|
    "loss" -> scHugeLoss,
    "grad" -> scHugeGrad
  |>,
  "mag_mse_asym" -> <|
    "grad" -> magMseGrad
  |>,
  "ms_0d" -> <|
    "loss" -> ms0dLoss,
    "grad" -> ms0dGrad
  |>,
  "weighted_extreme" -> <|
    "loss" -> wMseLoss,
    "grad" -> wMseGrad
  |>
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
