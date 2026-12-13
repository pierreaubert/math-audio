(* math-qa case math-qa.analog-hammerstein-ad2.v1.
   Independent Wolfram oracle for HammersteinModel (AntiAliasing::Adaa2)
   across branch orders k = 1..5 on sub-1e-12 -> 1e-4 steps where unstabilized
   dilog_neg / log_cosh / tanh_ad2 formulas suffer catastrophic cancellation. *)

Off[General::munfl];

chebTanh[k_, x_] := ChebyshevT[k, Tanh[x]];

tentOut[k_, xm2_, xm1_, x0_] := Module[{tail, lead},
  tail = If[xm2 == xm1, 0.5 * chebTanh[k, xm1],
    NIntegrate[t * chebTanh[k, xm2 + t * (xm1 - xm2)], {t, 0, 1}, WorkingPrecision -> 32]];
  lead = If[xm1 == x0, 0.5 * chebTanh[k, x0],
    NIntegrate[(1 - t) * chebTanh[k, xm1 + t * (x0 - xm1)], {t, 0, 1}, WorkingPrecision -> 32]];
  tail + lead
];

dcBlock[seq_, sr_] := Module[{c = Exp[-2 Pi * 20 / sr], xprev = 0, yprev = 0, out = {}},
  Do[
    Module[{y = x - xprev + c * yprev},
      xprev = x;
      yprev = y;
      AppendTo[out, y];
    ],
    {x, seq}
  ];
  out
];

runOrder[k_, seq_, sr_] := Module[{s = SetPrecision[seq, 40], ext, adaa, dc},
  ext = Join[{0, 0}, s];
  adaa = Table[tentOut[k, ext[[i]], ext[[i + 1]], ext[[i + 2]]], {i, 1, Length[s]}];
  dc = dcBlock[adaa, sr];
  N[#, 16] & /@ dc
];

clean[v_] := If[Abs[v] < 10^-30, 0, N[v, 16]];

seq = {4.0*^-13, 1.0005*^-4, 1.0005*^-4, -4.0*^-13, -1.0005*^-4, 0.0};
sr = 48000;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.analog-hammerstein-ad2.v1",
  "sample_rate" -> sr,
  "input" -> seq,
  "order1_out" -> (clean /@ runOrder[1, seq, sr]),
  "order2_out" -> (clean /@ runOrder[2, seq, sr]),
  "order3_out" -> (clean /@ runOrder[3, seq, sr]),
  "order4_out" -> (clean /@ runOrder[4, seq, sr]),
  "order5_out" -> (clean /@ runOrder[5, seq, sr])
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
