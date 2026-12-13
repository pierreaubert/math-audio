(* math-qa case math-qa.dsp-hammerstein-fit.v1.
   Independent Wolfram reference for 5th-order finite-memory Parallel Hammerstein
   system identification:
   1. Exact stacked polynomial convolution and LeastSquares tap recovery
      across 5 multi-tone training inputs and 1 held-out input (support=3, guard=8).
   2. Exact centered RMS of a constant non-zero capture (0.3 repeated) is 0,
      requiring InvalidRequest rejection rather than 1e-16 drift division.
   3. Power-5 overflow bound (MaxDouble^(1/5)) confirming finite 1e70 held-out
      reference overflows binary64 in x^5 (NonFiniteInput, not ResourceLimit). *)

Off[General::munfl];

nIn = 48;
support = 3;
guard = 8;
nOut = nIn + support - 1 + guard;
orders = 5;

makeRef[amp_, phase_] := Table[
  N[amp * (0.53 * Sin[0.17 * t + phase] + 0.31 * Cos[0.43 * t - 0.7 * phase] + 0.16 * Sin[0.071 * t + 1.3 * phase]), 30],
  {t, 0, nIn - 1}
];

refs = Table[makeRef[0.25 + 0.05 * r, 0.37 * r], {r, 0, 4}];
heldRef = makeRef[0.38, 0.91];

tapsTrue = Flatten[Table[
  N[((-1)^(order + tap)) * (0.11 / (order + 1)) / (tap + 1), 30],
  {order, 0, orders - 1}, {tap, 0, support - 1}
]];

polyConv[x_, taps_] := Module[{y = ConstantArray[N[0, 30], nOut], p},
  Do[
    p = x^(order + 1);
    Do[
      Do[
        y[[n + tap - 1]] += taps[[order * support + tap]] * p[[n]],
        {tap, 1, support}
      ],
      {n, 1, nIn}
    ],
    {order, 0, orders - 1}
  ];
  y
];

buildBlock[x_] := Module[{m = ConstantArray[N[0, 30], {nOut, orders * support}], p},
  Do[
    p = x^(order + 1);
    Do[
      Do[
        m[[n + tap - 1, order * support + tap]] = p[[n]],
        {tap, 1, support}
      ],
      {n, 1, nIn}
    ],
    {order, 0, orders - 1}
  ];
  m
];

designMat = ArrayFlatten[Map[{buildBlock[#]} &, refs]];
trainTargets = Map[polyConv[#, tapsTrue] &, refs];
heldTarget = polyConv[heldRef, tapsTrue];

tapsLs = LeastSquares[designMat, Flatten[trainTargets]];
heldPred = polyConv[heldRef, tapsLs];

centeredRms[v_] := Module[{mu = Mean[v]},
  Sqrt[Mean[(v - mu)^2]]
];

constCapture = ConstantArray[3/10, nOut];
constCenteredRms = N[centeredRms[constCapture], 17];

maxPower5Safe = N[(1.7976931348623157*^308)^(1/5), 17];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-hammerstein-fit.v1",
  "n_in" -> nIn,
  "support" -> support,
  "guard" -> guard,
  "n_out" -> nOut,
  "refs" -> N[refs, 17],
  "train_targets" -> N[trainTargets, 17],
  "held_ref" -> N[heldRef, 17],
  "held_target" -> N[heldTarget, 17],
  "taps_expected" -> N[tapsLs, 17],
  "held_pred_expected" -> N[heldPred, 17],
  "constant_centered_rms" -> constCenteredRms,
  "max_power5_safe_amplitude" -> maxPower5Safe
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
