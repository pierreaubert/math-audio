(* math-qa case math-qa.ad-peq-nonfinite.v1.
   Exact finite baseline for ParametricEq (Peak, Lowshelf, Highshelf) and
   smoothness/sparsity priors alongside non-finite parameter rejection
   invariants: verifies that ParametricEq::forward/backward and PEQ prior
   functions reject NaN / +/-Inf parameters consistently with Err instead of
   silently sanitizing forward while writing NaN into param_grad. *)

Off[General::munfl];
sr = 48000;
nfft = 32;
fcRaw = -1.5;
qRaw = 0.4;
gainDb = 6;

rbjResponse[kind_, fRaw_, qR_, gDb_, bin_] := Module[
  {fc, q, a, w0, cs, alpha, t, b0, b1, b2, a0, a1, a2, z},
  fc = (sr/2)/(1 + Exp[-fRaw]);
  q = Exp[qR];
  a = 10^(gDb/40);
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
  z = Exp[I 2 Pi bin/nfft];
  (b0 + b1/z + b2/z^2)/(a0 + a1/z + a2/z^2)
];

complexPair[v_] := {N[Re[v], 16], N[Im[v], 16]};
bins = {0, 3, 16};
modes = {"peak", "lowshelf", "highshelf"};

responses = Table[
  <|
    "kind" -> m,
    "bins" -> bins,
    "response_re_im" -> (complexPair[rbjResponse[m, fcRaw, qRaw, gainDb, #]] & /@ bins)
  |>,
  {m, modes}
];

(* 2-section, 1-channel gains {6, -3} *)
g0 = 6; g1 = -3;
smoothVal = N[(g1 - g0)^2, 16];
smoothGrad = N[{2 (g0 - g1), 2 (g1 - g0)}, 16];
sparseVal = N[(Abs[g0] + Abs[g1])/2, 16];
sparseGrad = N[{Sign[g0]/2, Sign[g1]/2}, 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-peq-nonfinite.v1",
  "sample_rate_hz" -> sr,
  "nfft" -> nfft,
  "fc_raw" -> N[fcRaw, 16],
  "q_raw" -> N[qRaw, 16],
  "gain_db" -> N[gainDb, 16],
  "responses" -> responses,
  "prior_gains" -> {N[g0, 16], N[g1, 16]},
  "smoothness" -> smoothVal,
  "smoothness_grad" -> smoothGrad,
  "sparsity" -> sparseVal,
  "sparsity_grad" -> sparseGrad
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
