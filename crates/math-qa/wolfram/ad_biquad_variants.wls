(* math-qa case math-qa.ad-biquad-variants.v1.
   Exact closed-form RBJ frequency response H(z) and analytical loss gradients
   d/dtheta sum_k |H(z_k)|^2 via symbolic differentiation D[...] across:
   Peak, Lowshelf, Highshelf, Notch, AllPass (including Q=0.05, Q=100, +-24 dB). *)

Off[General::munfl];

evalFilter[kind_, fs_, nfft_, bins_, fcRaw_, qRaw_, gainDb_] := Module[
  {fc, q, A, w0, sn, cs, alpha, shelf, b0, b1, b2, a0, a1, a2,
   hFunc, lossExpr, dFc, dQ, dGain, resps, grads},
  fc[u_] := (fs/2) (1/(1 + Exp[-u]));
  q[v_] := Exp[v];
  A[g_] := 10^(g/40);
  w0[u_] := 2 Pi fc[u]/fs;
  sn[u_] := Sin[w0[u]];
  cs[u_] := Cos[w0[u]];
  alpha[u_, v_] := sn[u]/(2 q[v]);
  shelf[u_, v_, g_] := 2 Sqrt[A[g]] alpha[u, v];

  hFunc[u_, v_, g_, z_] := Module[{bb0, bb1, bb2, aa0, aa1, aa2},
    Which[
      kind === "Peak",
      bb0 = 1 + alpha[u, v] A[g]; bb1 = -2 cs[u]; bb2 = 1 - alpha[u, v] A[g];
      aa0 = 1 + alpha[u, v]/A[g]; aa1 = -2 cs[u]; aa2 = 1 - alpha[u, v]/A[g],
      kind === "Lowshelf",
      bb0 = A[g] ((A[g] + 1) - (A[g] - 1) cs[u] + shelf[u, v, g]);
      bb1 = 2 A[g] ((A[g] - 1) - (A[g] + 1) cs[u]);
      bb2 = A[g] ((A[g] + 1) - (A[g] - 1) cs[u] - shelf[u, v, g]);
      aa0 = (A[g] + 1) + (A[g] - 1) cs[u] + shelf[u, v, g];
      aa1 = -2 ((A[g] - 1) + (A[g] + 1) cs[u]);
      aa2 = (A[g] + 1) + (A[g] - 1) cs[u] - shelf[u, v, g],
      kind === "Highshelf",
      bb0 = A[g] ((A[g] + 1) + (A[g] - 1) cs[u] + shelf[u, v, g]);
      bb1 = -2 A[g] ((A[g] - 1) + (A[g] + 1) cs[u]);
      bb2 = A[g] ((A[g] + 1) + (A[g] - 1) cs[u] - shelf[u, v, g]);
      aa0 = (A[g] + 1) - (A[g] - 1) cs[u] + shelf[u, v, g];
      aa1 = 2 ((A[g] - 1) - (A[g] + 1) cs[u]);
      aa2 = (A[g] + 1) - (A[g] - 1) cs[u] - shelf[u, v, g],
      kind === "Notch",
      bb0 = 1; bb1 = -2 cs[u]; bb2 = 1;
      aa0 = 1 + alpha[u, v]; aa1 = -2 cs[u]; aa2 = 1 - alpha[u, v],
      kind === "AllPass",
      bb0 = 1 - alpha[u, v]; bb1 = -2 cs[u]; bb2 = 1 + alpha[u, v];
      aa0 = 1 + alpha[u, v]; aa1 = -2 cs[u]; aa2 = 1 - alpha[u, v]
    ];
    (bb0 + bb1 z + bb2 z^2)/(aa0 + aa1 z + aa2 z^2)
  ];

  hMagSq[u_, v_, g_, k_] := Module[{theta = -2 Pi k/nfft, z, h},
    z = Cos[theta] + I Sin[theta];
    h = hFunc[u, v, g, z];
    Re[h]^2 + Im[h]^2
  ];

  lossExpr[u_, v_, g_] := Total[Table[
    Module[{theta = -2 Pi k/nfft, z, h, hr, hi},
      z = Exp[I theta];
      h = hFunc[u, v, g, z];
      ComplexExpand[Re[h]^2 + Im[h]^2, TargetFunctions -> {Re, Im}]
    ],
    {k, 0, nfft/2}
  ]];

  cleanNum[x_] := If[Abs[x] < 10^-18, 0., N[x, 16]];

  (* Evaluate numerically with high precision for complex responses and symbolic derivatives *)
  resps = Table[
    Module[{z = Exp[-I 2 Pi k/nfft], hv},
      hv = N[hFunc[fcRaw, qRaw, gainDb, z], 20];
      {cleanNum[Re[hv]], cleanNum[Im[hv]]}
    ],
    {k, bins}
  ];

  (* Use exact symbolic differentiation wrt u, v, g *)
  Module[{uSym, vSym, gSym, lExpr, gU, gV, gG},
    lExpr = Total[Table[
      Module[{theta = -2 Pi k/nfft, c1, s1, c2, s2, bb0, bb1, bb2, aa0, aa1, aa2, nr, ni, dr, di},
        c1 = Cos[theta]; s1 = Sin[theta];
        c2 = Cos[2 theta]; s2 = Sin[2 theta];
        Which[
          kind === "Peak",
          bb0 = 1 + alpha[uSym, vSym] A[gSym]; bb1 = -2 cs[uSym]; bb2 = 1 - alpha[uSym, vSym] A[gSym];
          aa0 = 1 + alpha[uSym, vSym]/A[gSym]; aa1 = -2 cs[uSym]; aa2 = 1 - alpha[uSym, vSym]/A[gSym],
          kind === "Lowshelf",
          bb0 = A[gSym] ((A[gSym] + 1) - (A[gSym] - 1) cs[uSym] + shelf[uSym, vSym, gSym]);
          bb1 = 2 A[gSym] ((A[gSym] - 1) - (A[gSym] + 1) cs[uSym]);
          bb2 = A[gSym] ((A[gSym] + 1) - (A[gSym] - 1) cs[uSym] - shelf[uSym, vSym, gSym]);
          aa0 = (A[gSym] + 1) + (A[gSym] - 1) cs[uSym] + shelf[uSym, vSym, gSym];
          aa1 = -2 ((A[gSym] - 1) + (A[gSym] + 1) cs[uSym]);
          aa2 = (A[gSym] + 1) + (A[gSym] - 1) cs[uSym] - shelf[uSym, vSym, gSym],
          kind === "Highshelf",
          bb0 = A[gSym] ((A[gSym] + 1) + (A[gSym] - 1) cs[uSym] + shelf[uSym, vSym, gSym]);
          bb1 = -2 A[gSym] ((A[gSym] - 1) + (A[gSym] + 1) cs[uSym]);
          bb2 = A[gSym] ((A[gSym] + 1) + (A[gSym] - 1) cs[uSym] - shelf[uSym, vSym, gSym]);
          aa0 = (A[gSym] + 1) - (A[gSym] - 1) cs[uSym] + shelf[uSym, vSym, gSym];
          aa1 = 2 ((A[gSym] - 1) - (A[gSym] + 1) cs[uSym]);
          aa2 = (A[gSym] + 1) - (A[gSym] - 1) cs[uSym] - shelf[uSym, vSym, gSym],
          kind === "Notch",
          bb0 = 1; bb1 = -2 cs[uSym]; bb2 = 1;
          aa0 = 1 + alpha[uSym, vSym]; aa1 = -2 cs[uSym]; aa2 = 1 - alpha[uSym, vSym],
          kind === "AllPass",
          bb0 = 1 - alpha[uSym, vSym]; bb1 = -2 cs[uSym]; bb2 = 1 + alpha[uSym, vSym];
          aa0 = 1 + alpha[uSym, vSym]; aa1 = -2 cs[uSym]; aa2 = 1 - alpha[uSym, vSym]
        ];
        nr = bb0 + bb1 c1 + bb2 c2;
        ni = bb1 s1 + bb2 s2;
        dr = aa0 + aa1 c1 + aa2 c2;
        di = aa1 s1 + aa2 s2;
        ((nr - (1/2) dr + (3/10) di)^2 + (ni - (3/10) dr - (1/2) di)^2)/(dr^2 + di^2)
      ],
      {k, 0, nfft/2}
    ]];
    gU = cleanNum[D[lExpr, uSym] /. {uSym -> fcRaw, vSym -> qRaw, gSym -> gainDb}];
    gV = cleanNum[D[lExpr, vSym] /. {uSym -> fcRaw, vSym -> qRaw, gSym -> gainDb}];
    gG = cleanNum[D[lExpr, gSym] /. {uSym -> fcRaw, vSym -> qRaw, gSym -> gainDb}];
    grads = If[kind === "Notch" || kind === "AllPass", {gU, gV}, {gU, gV, gG}];
  ];

  <|
    "kind" -> kind,
    "fs" -> N[fs, 16],
    "nfft" -> nfft,
    "bins" -> bins,
    "fc_raw" -> N[fcRaw, 16],
    "q_raw" -> N[qRaw, 16],
    "gain_db" -> N[gainDb, 16],
    "response_re_im" -> resps,
    "grads" -> grads
  |>
];

nfft = 64;
fs = 48000;
bins = {0, 2, 8, 16, 32};

fcRaw1 = Log[(1500/24000)/(1 - 1500/24000)];
fcRaw2 = Log[(6000/24000)/(1 - 6000/24000)];

cases = {
  evalFilter["Peak", fs, nfft, bins, fcRaw1, Log[2.5], 6],
  evalFilter["Peak", fs, nfft, bins, fcRaw2, Log[100], -24],
  evalFilter["Lowshelf", fs, nfft, bins, fcRaw1, Log[0.05], 24],
  evalFilter["Highshelf", fs, nfft, bins, fcRaw2, Log[0.707], -12],
  evalFilter["Notch", fs, nfft, bins, fcRaw1, Log[10], 0],
  evalFilter["AllPass", fs, nfft, bins, fcRaw2, Log[1.5], 0]
};

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-biquad-variants.v1",
  "cases" -> cases
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
