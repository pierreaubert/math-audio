(* math-qa case math-qa.ad-peq-endpoint-margin.v1.
   Exact RBJ peaking and shelving biquad complex responses at DC (z = 1) and
   Nyquist (z = -1) across extreme near-DC and near-Nyquist frequencies
   and extreme Q / gain_db regimes. Tests that ParametricEq avoids 0/0 NaNs
   and pole rounding onto the unit circle. *)

Off[General::munfl];
sr = 48000;
nfft = 64;

rbjEndpoint[kind_, fc_, q_, gainDb_, z_] := Module[
  {a, w0, cs, alpha, t, b0, b1, b2, a0, a1, a2},
  a = 10^(gainDb/40);
  w0 = 2 Pi fc/sr;
  cs = Cos[w0];
  alpha = Sin[w0]/(2 q);
  t = 2 Sqrt[a] alpha;
  Which[
    kind === "peak",
      b0 = 1 + alpha a; b1 = -2 cs; b2 = 1 - alpha a;
      a0 = 1 + alpha/a; a1 = -2 cs; a2 = 1 - alpha/a;,
    kind === "lowshelf",
      b0 = a ((a + 1) - (a - 1) cs + t);
      b1 = 2 a ((a - 1) - (a + 1) cs);
      b2 = a ((a + 1) - (a - 1) cs - t);
      a0 = (a + 1) + (a - 1) cs + t;
      a1 = -2 ((a - 1) + (a + 1) cs);
      a2 = (a + 1) + (a - 1) cs - t;,
    kind === "highshelf",
      b0 = a ((a + 1) + (a - 1) cs + t);
      b1 = -2 a ((a - 1) + (a + 1) cs);
      b2 = a ((a + 1) + (a - 1) cs - t);
      a0 = (a + 1) - (a - 1) cs + t;
      a1 = 2 ((a - 1) - (a + 1) cs);
      a2 = (a + 1) - (a - 1) cs - t;
  ];
  (b0 + b1/z + b2/z^2)/(a0 + a1/z + a2/z^2)
];

complexPair[v_] := {N[Re[v], 16], N[Im[v], 16]};

(* Exact symbolic limits as fc -> 0+ and fc -> sr/2- *)
cases = {
  <|"kind" -> "peak", "fc_raw" -> -40, "q" -> 1/10, "gain_db" -> -24|>,
  <|"kind" -> "peak", "fc_raw" -> 20, "q" -> 1/10, "gain_db" -> -60|>,
  <|"kind" -> "lowshelf", "fc_raw" -> -40, "q" -> 1/10, "gain_db" -> -24|>,
  <|"kind" -> "lowshelf", "fc_raw" -> 20, "q" -> 1/10, "gain_db" -> -60|>,
  <|"kind" -> "highshelf", "fc_raw" -> -40, "q" -> 1/10, "gain_db" -> -24|>,
  <|"kind" -> "highshelf", "fc_raw" -> -20, "q" -> 20, "gain_db" -> 60|>,
  <|"kind" -> "highshelf", "fc_raw" -> 40, "q" -> 20, "gain_db" -> 24|>
};

evalCase[c_] := Module[{fc, q, g, dc, nyq},
  (* Exact positive in-band fc for analytic RBJ evaluation *)
  fc = (sr/2) / (1 + Exp[-c["fc_raw"]]);
  q = c["q"];
  g = c["gain_db"];
  dc = rbjEndpoint[c["kind"], fc, q, g, 1];
  nyq = rbjEndpoint[c["kind"], fc, q, g, -1];
  <|
    "kind" -> c["kind"],
    "fc_raw" -> N[c["fc_raw"], 16],
    "q" -> N[q, 16],
    "gain_db" -> N[g, 16],
    "dc_re_im" -> complexPair[dc],
    "nyq_re_im" -> complexPair[nyq]
  |>
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-peq-endpoint-margin.v1",
  "sample_rate_hz" -> sr,
  "nfft" -> nfft,
  "entries" -> (evalCase /@ cases)
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
