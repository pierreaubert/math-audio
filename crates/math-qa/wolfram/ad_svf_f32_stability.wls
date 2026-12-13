(* math-qa case math-qa.ad-svf-f32-stability.v1.
   Exact Zavalishin TPT SVF complex transfer function at DC (z = 1) and
   Nyquist (z = -1) across all 8 SVF filter modes, plus an interior bin check
   at high Q / high gain. Verifies that f32 SvFilter remains stable and free of
   pole-rounding or cancellation NaNs under extreme low-fc and high-Q regimes. *)

Off[General::munfl];
sr = 48000.;
nfft = 64;

svfEndpoint[mode_, fc_, r_, gainDb_, f_] := Module[
  {g, k, a, sn, denom, hp, bp, lp, gp, snp, denomp, hpp, bpp, lpp},
  g = Tan[Pi fc/sr];
  k = r;
  a = 10^(gainDb/40);
  If[f == 0,
    (* Exact DC limit s -> 0 *)
    Which[
      mode === "lowpass", 1,
      mode === "highpass", 0,
      mode === "bandpass", 0,
      mode === "notch", 1,
      mode === "allpass", 1,
      mode === "peak", 1,
      mode === "lowshelf", a^2,
      mode === "highshelf", 1
    ],
    If[f == sr/2,
      (* Exact Nyquist limit s -> Infinity *)
      Which[
        mode === "lowpass", 0,
        mode === "highpass", 1,
        mode === "bandpass", 0,
        mode === "notch", 1,
        mode === "allpass", 1,
        mode === "peak", 1,
        mode === "lowshelf", 1,
        mode === "highshelf", a^2
      ],
      (* General interior frequency *)
      sn = I Tan[Pi f/sr]/g;
      denom = sn^2 + k sn + 1;
      hp = sn^2/denom; bp = sn/denom; lp = 1/denom;
      Which[
        mode === "lowpass", lp,
        mode === "highpass", hp,
        mode === "bandpass", bp,
        mode === "notch", hp + lp,
        mode === "allpass", (sn^2 - k sn + 1)/denom,
        mode === "peak", (sn^2 + (k a) sn + 1)/(sn^2 + (k/a) sn + 1),
        mode === "lowshelf",
          gp = g/Sqrt[a];
          snp = I Tan[Pi f/sr]/gp;
          denomp = snp^2 + k snp + 1;
          (snp^2 + (k a) snp + a^2)/denomp,
        mode === "highshelf",
          gp = g Sqrt[a];
          snp = I Tan[Pi f/sr]/gp;
          denomp = snp^2 + k snp + 1;
          (a^2 snp^2 + (k a) snp + 1)/denomp
      ]
    ]
  ]
];

complexPair[v_] := {N[Re[v], 16], N[Im[v], 16]};
modes = {"lowpass", "highpass", "bandpass", "notch", "peak", "lowshelf", "highshelf", "allpass"};

regime1 = Table[
  <|
    "mode" -> m,
    "fc_hz" -> 0.,
    "r" -> 1/20,
    "gain_db" -> -24.,
    "dc_re_im" -> complexPair[svfEndpoint[m, 25., 1/20, -24, 0]],
    "nyq_re_im" -> complexPair[svfEndpoint[m, 25., 1/20, -24, sr/2]]
  |>,
  {m, modes}
];

regime2 = Table[
  <|
    "mode" -> m,
    "fc_hz" -> 23952.,
    "r" -> 1/1000000,
    "gain_db" -> 0.,
    "dc_re_im" -> complexPair[svfEndpoint[m, 23952, 1/1000000, 0, 0]],
    "nyq_re_im" -> complexPair[svfEndpoint[m, 23952, 1/1000000, 0, sr/2]]
  |>,
  {m, modes}
];

(* Interior bin 2 (f = 1500 Hz) at fc = 1500 Hz, R = 0.05, gain_db = 24 dB *)
regime3 = Table[
  <|
    "mode" -> m,
    "fc_hz" -> 1500.,
    "r" -> 0.05,
    "gain_db" -> 24.,
    "bin" -> 2,
    "resp_re_im" -> complexPair[svfEndpoint[m, 1500, 1/20, 24, 2 sr/nfft]]
  |>,
  {m, modes}
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-svf-f32-stability.v1",
  "sample_rate_hz" -> sr,
  "nfft" -> nfft,
  "dc_clamped_entries" -> regime1,
  "high_q_nyquist_entries" -> regime2,
  "interior_entries" -> regime3
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
