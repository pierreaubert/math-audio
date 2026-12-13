(* math-qa case math-qa.analog-hermite-extreme.v1.
   Independent Wolfram oracle for HermiteAdaaProcessor on extreme out-of-range
   finite inputs (1e200 -> 0.0) and boundary-straddling inputs (10.0 -> 0.0 -> -10.0)
   for f(x) = Tanh[x] with linear extrapolation outside [-6, 6]. *)

Off[General::munfl];

xMin = -6;
xMax = 6;
fTable[x_] := Which[
  x <= xMin, Tanh[xMin] + Sech[xMin]^2 * (x - xMin),
  x >= xMax, Tanh[xMax] + Sech[xMax]^2 * (x - xMax),
  True, Tanh[x]
];

(* Exact piecewise integral for ADAA1 over [a, b] without overflow *)
adaa1Piece[u_, v_] := Which[
  u == v, fTable[u],
  (u <= xMin && v <= xMin) || (u >= xMax && v >= xMax), fTable[0.5 * u + 0.5 * v],
  True, NIntegrate[Tanh[u + t * (v - u)], {t, 0, 1}, WorkingPrecision -> 32]
];

adaa1Exact[a_, b_] := Module[{lo = Min[a, b], hi = Max[a, b], span, pts, res = 0},
  If[a == b, Return[fTable[a]]];
  If[(a <= xMin && b <= xMin) || (a >= xMax && b >= xMax), Return[fTable[0.5 * a + 0.5 * b]]];
  span = hi - lo;
  pts = Select[{lo, xMin, xMax, hi}, lo <= # <= hi &] // DeleteDuplicates // Sort;
  Do[
    Module[{u = pts[[k]], v = pts[[k + 1]]},
      res += ((v - u) / span) * adaa1Piece[u, v];
    ],
    {k, 1, Length[pts] - 1}
  ];
  res
];

(* Exact piecewise tent moments I^+(u, v), I^-(u, v) *)
tentPieces[u_, v_] := Which[
  u == v, {0.5 * fTable[u], 0.5 * fTable[u]},
  (u <= xMin && v <= xMin) || (u >= xMax && v >= xMax),
    {0.5 * fTable[(2/3)*u + (1/3)*v], 0.5 * fTable[(1/3)*u + (2/3)*v]},
  True, {
    NIntegrate[(1 - t) * Tanh[u + t * (v - u)], {t, 0, 1}, WorkingPrecision -> 32],
    NIntegrate[t * Tanh[u + t * (v - u)], {t, 0, 1}, WorkingPrecision -> 32]
  }
];

tentExact[a_, b_] := Module[{span = b - a, bps, pts, ts, lead = 0, tail = 0},
  If[a == b, Return[{0.5 * fTable[a], 0.5 * fTable[a]}]];
  If[(a <= xMin && b <= xMin) || (a >= xMax && b >= xMax),
    Return[{0.5 * fTable[(2/3)*a + (1/3)*b], 0.5 * fTable[(1/3)*a + (2/3)*b]}]];
  bps = If[a < b,
    Select[{xMin, xMax}, a < # < b &],
    Reverse[Select[{xMin, xMax}, b < # < a &]]
  ];
  pts = Join[{a}, bps, {b}];
  ts = (# - a) / span & /@ pts;
  Do[
    Module[{t0 = ts[[k]], t1 = ts[[k + 1]], dt, pm},
      dt = t1 - t0;
      If[dt > 0,
        pm = tentPieces[pts[[k]], pts[[k + 1]]];
        lead += dt * ((1 - t0) * pm[[1]] + (1 - t1) * pm[[2]]);
        tail += dt * (t0 * pm[[1]] + t1 * pm[[2]]);
      ];
    ],
    {k, 1, Length[pts] - 1}
  ];
  {lead, tail}
];

runAdaa1[seq_] := Module[{s = SetPrecision[seq, 250]},
  Table[If[k == 1, fTable[s[[1]]], adaa1Exact[s[[k - 1]], s[[k]]]], {k, 1, Length[s]}]
];

runAdaa2[seq_] := Module[{s = SetPrecision[seq, 250], tailPrev, out = {}, pm},
  tailPrev = 0.5 * fTable[s[[1]]];
  AppendTo[out, fTable[s[[1]]]];
  Do[
    pm = tentExact[s[[k - 1]], s[[k]]];
    AppendTo[out, tailPrev + pm[[1]]];
    tailPrev = pm[[2]];
    ,
    {k, 2, Length[s]}
  ];
  out
];

clean[v_] := If[Abs[v] < 10^-30, 0, N[v, 16]];

hugeSeq = {0, 10^200, 0, 0, 1/2};
straddleSeq = {10, 0, -10, 0};

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.analog-hermite-extreme.v1",
  "huge_in" -> (N[#, 16] & /@ hugeSeq),
  "huge_adaa1_out" -> (clean /@ runAdaa1[hugeSeq]),
  "huge_adaa2_out" -> (clean /@ runAdaa2[hugeSeq]),
  "straddle_in" -> (N[#, 16] & /@ straddleSeq),
  "straddle_adaa1_out" -> (clean /@ runAdaa1[straddleSeq]),
  "straddle_adaa2_out" -> (clean /@ runAdaa2[straddleSeq])
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
