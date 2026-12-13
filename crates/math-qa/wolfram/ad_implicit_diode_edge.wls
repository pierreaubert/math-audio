(* math-qa case math-qa.ad-implicit-diode-edge.v1.
   Exact implicit roots and IFT gradients for trapezoidal RC antiparallel
   Shockley diode clipper under:
   1. Violent sign-flip transient u = {-20000, 20000} with R = 10 Ohm.
   2. Zero-saturation-current linear limit Is = 0, u = {50, -80}, R = 100 Ohm, C = 0. *)

Off[General::munfl];

rOhm = 10;
cFarad = 10*10^-9;
iSat = 252/100 * 10^-9;
etaVt = 4529/100000;
fs = 48000;

gR = 1/rOhm;
gC = 2 * cFarad * fs;
gLin = gR + gC;
invVt = 1/etaVt;

solveClipper[u_List, s0_] := Module[{s = s0, v, vList = {}, sHist = {}, rhs},
  Do[
    AppendTo[sHist, s];
    rhs = gR * u[[i]] + s;
    v = v /. FindRoot[gLin * v + 2 * iSat * Sinh[v * invVt] == rhs, {v, 0},
      WorkingPrecision -> 40, AccuracyGoal -> 30, PrecisionGoal -> 30];
    AppendTo[vList, v];
    s = 2 * gC * v - s;,
    {i, Length[u]}
  ];
  {vList, sHist}
];

backwardClipper[u_List, vList_List, gradV_List] := Module[
  {n = Length[u], gradSNext = 0, gradU = ConstantArray[0, Length[u]],
   gradR = 0, gradC = 0, gradIs = 0, gradVt = 0,
   dgRdr = -1/(rOhm^2), dgCdc = 2*fs, v, totalGv, dfDv, dfDr, dfDc, dfDis, dfDvt, lam},
  Do[
    v = vList[[i]];
    totalGv = gradV[[i]] + 2 * gC * gradSNext;
    gradC += 2 * dgCdc * v * gradSNext;
    dfDv = gLin + 2 * iSat * invVt * Cosh[v * invVt];
    dfDr = dgRdr * (v - u[[i]]);
    dfDc = dgCdc * v;
    dfDis = 2 * Sinh[v * invVt];
    dfDvt = -2 * iSat * Cosh[v * invVt] * v * invVt^2;
    lam = totalGv / dfDv;
    gradR -= lam * dfDr;
    gradC -= lam * dfDc;
    gradIs -= lam * dfDis;
    gradVt -= lam * dfDvt;
    gradU[[i]] = lam * gR;
    gradSNext = lam - gradSNext;,
    {i, n, 1, -1}
  ];
  {gradU, gradSNext, gradR, gradC, gradIs, gradVt}
];

uViolent = {-20000, 20000};
gradViolent = {1, -1/2};
{vViolent, sViolent} = solveClipper[uViolent, 0];
{guViolent, gs0Violent, grViolent, gcViolent, gisViolent, gvtViolent} =
  backwardClipper[uViolent, vViolent, gradViolent];

(* Linear limit Is = 0, C = 0, R = 100, u = {50, -80} -> exact v = u *)
uLinear = {50, -80};
vLinear = uLinear;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-implicit-diode-edge.v1",
  "violent_u" -> N[uViolent, 16],
  "violent_grad_v" -> N[gradViolent, 16],
  "violent_v_out" -> N[vViolent, 16],
  "violent_grad_u" -> N[guViolent, 16],
  "violent_grad_s0" -> N[gs0Violent, 16],
  "violent_grad_r" -> N[grViolent, 16],
  "violent_grad_c" -> N[gcViolent, 16],
  "violent_grad_is" -> N[gisViolent, 16],
  "violent_grad_vt" -> N[gvtViolent, 16],
  "linear_u" -> N[uLinear, 16],
  "linear_v_out" -> N[vLinear, 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
