(* math-qa case math-qa.analog-faraday-core.v1.
   Independent Wolfram oracle for FaradayCoreModel (crates/math-analog/src/faraday.rs):
   Leaky trapezoidal integration + KCL nonlinear core reluctance solved via
   high-precision FindRoot across:
   1. moderate_50hz: 50 Hz sine at 48 kHz (V/f saturation regime)
   2. overdrive_step: large step overdrive [100, 200, -200, 1000, 100, 0, 0, 0] at 48 kHz
   3. deep_saturation_8k: 50 V DC step at 8 kHz (drives |Phi/Phi0| > 15) *)

Off[General::munfl];

solveFaraday[rW_, rL_, l0_, cSat_, phi0_, fs_, inputs_] := Module[
  {gW = 1/rW, gL = 1/rL, gLin, dt = 1/fs, halfDt, rLeak,
   phiPrev = 0, vcPrev = 0, vOut = {}, phiOut = {},
   iMag, phiHist, vin, sol, vc, phiCurr},
  gLin = gW + gL;
  halfDt = dt/2;
  rLeak = Exp[-2*Pi/fs];
  iMag[phi_] := Module[{u = Clip[phi/phi0, {-15, 15}]},
    phi/l0 + cSat*phi*Sinh[u]^2
  ];
  Do[
    vin = SetPrecision[inputs[[k]], 35];
    phiHist = rLeak * phiPrev + halfDt * vcPrev;
    sol = FindRoot[
      gLin * vc + iMag[phiHist + halfDt * vc] - gW * vin == 0,
      {vc, 0},
      WorkingPrecision -> 30,
      AccuracyGoal -> 20,
      PrecisionGoal -> 20,
      MaxIterations -> 200
    ];
    vc = vc /. sol;
    phiCurr = phiHist + halfDt * vc;
    AppendTo[vOut, N[vc * (rW + rL) / rL, 16]];
    AppendTo[phiOut, N[phiCurr, 16]];
    phiPrev = phiCurr;
    vcPrev = vc;,
    {k, 1, Length[inputs]}
  ];
  <|"v_out" -> vOut, "flux" -> phiOut|>
];

rW = 80;
rL = 600;
l0 = 5/2;
cSat = 40;
phi0 = 25/10000;

inMod = Table[N[1.5 * Sin[2 * Pi * 50 * n / 48000], 16], {n, 0, 15}];
resMod = solveFaraday[rW, rL, l0, cSat, phi0, 48000, inMod];

inOver = {100.0, 200.0, -200.0, 1000.0, 100.0, 0.0, 0.0, 0.0};
resOver = solveFaraday[rW, rL, l0, cSat, phi0, 48000, inOver];

inDeep = Table[1500.0, {12}];
resDeep = solveFaraday[rW, rL, l0, cSat, phi0, 8000, inDeep];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.analog-faraday-core.v1",
  "r_winding" -> rW,
  "r_load" -> rL,
  "l0" -> 2.5,
  "c_sat" -> cSat,
  "phi0" -> 0.0025,
  "cases" -> {
    <|"id" -> "moderate_50hz", "sample_rate" -> 48000.0, "v_in" -> inMod, "v_out" -> resMod["v_out"], "flux" -> resMod["flux"]|>,
    <|"id" -> "overdrive_step", "sample_rate" -> 48000.0, "v_in" -> inOver, "v_out" -> resOver["v_out"], "flux" -> resOver["flux"]|>,
    <|"id" -> "deep_saturation_8k", "sample_rate" -> 8000.0, "v_in" -> inDeep, "v_out" -> resDeep["v_out"], "flux" -> resDeep["flux"]|>
  }
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
