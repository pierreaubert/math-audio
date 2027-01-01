(* math-qa case math-qa.iir-lr-crossover-filtfilt.v1.
   Exact Linkwitz-Riley 4th-order (LR4) and 8th-order (LR8) complex frequency
   responses, allpass unity magnitude sum |H_lp + H_hp| = 1, and zero-phase
   filtfilt squared magnitude response |H(e^{j w})|^2. *)

Off[General::munfl];
sr = 48000.;
qBw2 = N[1/Sqrt[2], 30];

rbjH[kind_, fc_, q_, f_] := Module[{w0, cw, al, b0, b1, b2, a0, a1, a2, w, z},
  w0 = N[2 Pi fc/sr, 30];
  cw = Cos[w0];
  al = Sin[w0]/(2 q);
  If[kind === "lp",
    b0 = (1 - cw)/2; b1 = 1 - cw; b2 = (1 - cw)/2;,
    b0 = (1 + cw)/2; b1 = -(1 + cw); b2 = (1 + cw)/2;
  ];
  a0 = 1 + al; a1 = -2 cw; a2 = 1 - al;
  w = N[2 Pi f/sr, 30];
  z = Exp[-I w];
  (b0 + b1 z + b2 z^2)/(a0 + a1 z + a2 z^2)
];

cPair[v_] := {N[Re[v], 16], N[Im[v], 16]};

lr4Fc = 1000.;
lr4Freqs = {100., 500., 1000., 2000., 5000., 10000.};
lr4Lp = cPair[rbjH["lp", lr4Fc, qBw2, #]^2] & /@ lr4Freqs;
lr4Hp = cPair[rbjH["hp", lr4Fc, qBw2, #]^2] & /@ lr4Freqs;

lr8Fc = 2000.;
q1 = N[1/(2 Sin[Pi/8]), 30];
q2 = N[1/(2 Sin[3 Pi/8]), 30];
lr8Freqs = {500., 1000., 2000., 4000., 10000.};
lr8Lp = cPair[(rbjH["lp", lr8Fc, q1, #] rbjH["lp", lr8Fc, q2, #])^2] & /@ lr8Freqs;
lr8Hp = cPair[(rbjH["hp", lr8Fc, q1, #] rbjH["hp", lr8Fc, q2, #])^2] & /@ lr8Freqs;

ffFc = 1500.;
ffFreqs = {200., 750., 1500., 3000., 6000.};
ffMagSq = N[Abs[rbjH["lp", ffFc, qBw2, #]]^2, 16] & /@ ffFreqs;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.iir-lr-crossover-filtfilt.v1",
  "sample_rate_hz" -> sr,
  "lr4_fc_hz" -> lr4Fc,
  "lr4_freqs_hz" -> lr4Freqs,
  "lr4_lp_re_im" -> lr4Lp,
  "lr4_hp_re_im" -> lr4Hp,
  "lr4_sum_mag" -> 1.,
  "lr4_tolerance" -> 1.*^-8,
  "lr8_fc_hz" -> lr8Fc,
  "lr8_freqs_hz" -> lr8Freqs,
  "lr8_lp_re_im" -> lr8Lp,
  "lr8_hp_re_im" -> lr8Hp,
  "lr8_sum_mag" -> 1.,
  "lr8_tolerance" -> 1.*^-8,
  "filtfilt_fc_hz" -> ffFc,
  "filtfilt_freqs_hz" -> ffFreqs,
  "filtfilt_mag_sq" -> ffMagSq,
  "filtfilt_tolerance" -> 1.*^-8
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
