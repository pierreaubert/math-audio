(* math-qa case math-qa.analog-circuits.v1.
   Independent Wolfram oracle for nonlinear analog circuit solvers in math-analog:
   1. Trapezoidal-rule RC antiparallel Shockley diode clipper solved via
      high-precision FindRoot on the continuous-time KCL equation, cross-checked
      against both WdfDiodeClipper and DkCircuit::<1, 1>::rc_shunt_nonlinear.
   2. Koren 12AX7A common-cathode plate load line solved via FindRoot at 5
      grid swings {-4, -2, 0, 2, 4} V, cross-checked against
      TriodeStageModel::plate_curve_table(). *)

Off[General::munfl];

(* 1. RC antiparallel Shockley diode clipper *)
fs = 48000;
rOhm = 2200;
cFarad = 10*10^-9;
iSat = 252*10^-11;
etaVt = 453*10^-4;
gR = 1/rOhm;
gC = 2*cFarad*fs;

diodeIn = Table[N[2.5 * Sin[2 * Pi * 1000 * n / fs], 16], {n, 0, 11}];
diodeOut = Module[{ih = 0, out = {}, vn, sol},
  Do[
    With[{vin = SetPrecision[diodeIn[[k]], 30]},
      sol = FindRoot[
        gC * v - ih + gR * (v - vin) + 2 * iSat * Sinh[v / etaVt] == 0,
        {v, 0},
        WorkingPrecision -> 30,
        AccuracyGoal -> 20,
        PrecisionGoal -> 20
      ];
      vn = v /. sol;
      AppendTo[out, N[vn, 16]];
      ih = 2 * gC * vn - ih;
    ],
    {k, 1, Length[diodeIn]}
  ];
  out
];

(* 2. Koren 12AX7A common-cathode plate load line *)
mu = 10124/100;
ex = 1267/1000;
kg1 = 10029/10;
kp = 69973/100;
kvb = 300;
vgBias = -3/2;
vp0 = 204174/1000;
ip0 = 9722*10^-7;
rAc = (150000 * 1000000) / (150000 + 1000000);

korenIp[vg_, vp_] := Module[{arg, e1},
  If[vp <= 0, Return[0]];
  arg = kp * (1/mu + vg / Sqrt[kvb + vp^2]);
  e1 = (vp / kp) * Log[1 + Exp[arg]];
  If[e1 <= 0, 0, 2 * e1^ex / kg1]
];

gridSwings = {-4.0, -2.0, 0.0, 2.0, 4.0};
plateAcOut = Table[
  Module[{vg = vgBias + SetPrecision[g, 30], sol},
    sol = FindRoot[
      pac + (korenIp[vg, vp0 + pac] - ip0) * rAc == 0,
      {pac, 0, -vp0 + 1, 350 - vp0},
      WorkingPrecision -> 25,
      AccuracyGoal -> 15,
      PrecisionGoal -> 15
    ];
    N[pac /. sol, 16]
  ],
  {g, gridSwings}
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.analog-circuits.v1",
  "diode" -> <|
    "sample_rate" -> fs,
    "r_ohm" -> rOhm,
    "c_farad" -> N[cFarad, 16],
    "i_sat" -> N[iSat, 16],
    "eta_vt" -> N[etaVt, 16],
    "v_in" -> diodeIn,
    "v_out" -> diodeOut
  |>,
  "triode" -> <|
    "grid_ac" -> gridSwings,
    "plate_ac" -> plateAcOut
  |>
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
