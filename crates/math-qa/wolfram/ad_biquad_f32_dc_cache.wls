(* math-qa case math-qa.ad-biquad-f32-dc-cache.v1.
   Exact closed-form references for two numerical/cache bugs in autodiff Biquad:
   1) Lowpass at fc = 5 Hz, fs = 192000 Hz (f32 DC cancellation 1 - cos(w) == 0 -> NaN).
   2) Bandpass at fc1 = 5 Hz, fc2 = 15 Hz, fs = 192000 Hz (f32 sin(w) - w cos(w) cancellation).
   3) Lowpass after fs change 48000 -> 96000 Hz with unchanged param (stale coeff_cache). *)

Off[General::munfl];

lowpassEval[fs_, nfft_, fcHz_] := Module[
  {fcRaw, fc, w0, sn, cs, alpha, b0, b1, b2, a0, a1, a2,
   uSym, lossExpr, gU, dcResp},
  fcRaw = Log[(fcHz/(fs/2))/(1 - fcHz/(fs/2))];
  fc[u_] := (fs/2)/(1 + Exp[-u]);
  w0[u_] := 2 Pi fc[u]/fs;
  sn[u_] := Sin[w0[u]];
  cs[u_] := Cos[w0[u]];
  alpha[u_] := sn[u]/Sqrt[2];

  dcResp = Module[{z = 1, bb0, bb1, bb2, aa0, aa1, aa2},
    bb0 = (1 - cs[fcRaw])/2; bb1 = 1 - cs[fcRaw]; bb2 = bb0;
    aa0 = 1 + alpha[fcRaw]; aa1 = -2 cs[fcRaw]; aa2 = 1 - alpha[fcRaw];
    N[(bb0 + bb1 z + bb2 z^2)/(aa0 + aa1 z + aa2 z^2), 20]
  ];

  lossExpr = Total[Table[
    Module[{theta = -2 Pi k/nfft, c1, s1, c2, s2, bb0, bb1, bb2, aa0, aa1, aa2, nr, ni, dr, di},
      c1 = Cos[theta]; s1 = Sin[theta];
      c2 = Cos[2 theta]; s2 = Sin[2 theta];
      bb0 = (1 - cs[uSym])/2; bb1 = 1 - cs[uSym]; bb2 = bb0;
      aa0 = 1 + alpha[uSym]; aa1 = -2 cs[uSym]; aa2 = 1 - alpha[uSym];
      nr = bb0 + bb1 c1 + bb2 c2; ni = bb1 s1 + bb2 s2;
      dr = aa0 + aa1 c1 + aa2 c2; di = aa1 s1 + aa2 s2;
      (nr^2 + ni^2)/(dr^2 + di^2)
    ],
    {k, 0, nfft/2}
  ]];
  gU = N[D[lossExpr, uSym] /. uSym -> fcRaw, 16];
  <|
    "fs" -> N[fs, 16],
    "nfft" -> nfft,
    "fc_hz" -> N[fcHz, 16],
    "fc_raw" -> N[fcRaw, 16],
    "dc_re_im" -> {N[Re[dcResp], 16], N[Im[dcResp], 16]},
    "grad_fc_raw" -> gU
  |>
];

bandpassEval[fs_, nfft_, fc1Hz_, fc2Hz_] := Module[
  {fc1Raw, fc2Raw, fc1, fc2, wc, bw, cc, sn, cs, alpha, uSym, vSym, lossExpr, gU, gV},
  fc1Raw = Log[(fc1Hz/(fs/2))/(1 - fc1Hz/(fs/2))];
  fc2Raw = Log[(fc2Hz/(fs/2))/(1 - fc2Hz/(fs/2))];
  fc1[u_] := (fs/2)/(1 + Exp[-u]);
  fc2[v_] := (fs/2)/(1 + Exp[-v]);
  wc[u_, v_] := 2 Pi Sqrt[fc1[u] fc2[v]]/fs;
  bw[u_, v_] := Log[2, fc2[v]/fc1[u]];
  cc = Log[2]/2;
  sn[u_, v_] := Sin[wc[u, v]];
  cs[u_, v_] := Cos[wc[u, v]];
  alpha[u_, v_] := sn[u, v] Sinh[cc bw[u, v] wc[u, v]/sn[u, v]];

  lossExpr = Total[Table[
    Module[{theta = -2 Pi k/nfft, c1, s1, c2, s2, bb0, bb2, aa0, aa1, aa2, nr, ni, dr, di},
      c1 = Cos[theta]; s1 = Sin[theta];
      c2 = Cos[2 theta]; s2 = Sin[2 theta];
      bb0 = alpha[uSym, vSym]; bb2 = -bb0;
      aa0 = 1 + alpha[uSym, vSym]; aa1 = -2 cs[uSym, vSym]; aa2 = 1 - alpha[uSym, vSym];
      nr = bb0 + bb2 c2; ni = bb2 s2;
      dr = aa0 + aa1 c1 + aa2 c2; di = aa1 s1 + aa2 s2;
      (nr^2 + ni^2)/(dr^2 + di^2)
    ],
    {k, 0, nfft/2}
  ]];
  gU = N[D[lossExpr, uSym] /. {uSym -> fc1Raw, vSym -> fc2Raw}, 16];
  gV = N[D[lossExpr, vSym] /. {uSym -> fc1Raw, vSym -> fc2Raw}, 16];
  <|
    "fs" -> N[fs, 16],
    "nfft" -> nfft,
    "fc1_hz" -> N[fc1Hz, 16],
    "fc2_hz" -> N[fc2Hz, 16],
    "fc1_raw" -> N[fc1Raw, 16],
    "fc2_raw" -> N[fc2Raw, 16],
    "grad_fc1_raw" -> gU,
    "grad_fc2_raw" -> gV
  |>
];

(* Cache-invalidation test: same raw param (fc_raw = -2.0, gain = 1.0),
   filter_type changes Lowpass -> Highpass *)
filterWithRaw[fs_, nfft_, fcRaw_, isHighpass_] := Module[
  {fc, w0, sn, cs, alpha, uSym, lossExpr, gU},
  fc[u_] := (fs/2)/(1 + Exp[-u]);
  w0[u_] := 2 Pi fc[u]/fs;
  sn[u_] := Sin[w0[u]];
  cs[u_] := Cos[w0[u]];
  alpha[u_] := sn[u]/Sqrt[2];
  lossExpr = Total[Table[
    Module[{theta = -2 Pi k/nfft, c1, s1, c2, s2, bb0, bb1, bb2, aa0, aa1, aa2, nr, ni, dr, di},
      c1 = Cos[theta]; s1 = Sin[theta];
      c2 = Cos[2 theta]; s2 = Sin[2 theta];
      If[isHighpass,
        bb0 = (1 + cs[uSym])/2; bb1 = -(1 + cs[uSym]); bb2 = bb0,
        bb0 = (1 - cs[uSym])/2; bb1 = 1 - cs[uSym]; bb2 = bb0
      ];
      aa0 = 1 + alpha[uSym]; aa1 = -2 cs[uSym]; aa2 = 1 - alpha[uSym];
      nr = bb0 + bb1 c1 + bb2 c2; ni = bb1 s1 + bb2 s2;
      dr = aa0 + aa1 c1 + aa2 c2; di = aa1 s1 + aa2 s2;
      (nr^2 + ni^2)/(dr^2 + di^2)
    ],
    {k, 0, nfft/2}
  ]];
  gU = N[D[lossExpr, uSym] /. uSym -> fcRaw, 16];
  <|
    "fs" -> N[fs, 16],
    "nfft" -> nfft,
    "fc_raw" -> N[fcRaw, 16],
    "grad_fc_raw" -> gU
  |>
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-biquad-f32-dc-cache.v1",
  "lowpass_f32_dc" -> lowpassEval[192000, 64, 5],
  "bandpass_f32_dc" -> bandpassEval[192000, 64, 5, 15],
  "cache_lowpass" -> filterWithRaw[48000, 64, -2, False],
  "cache_highpass" -> filterWithRaw[48000, 64, -2, True]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
