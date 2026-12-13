(* math-qa case math-qa.rir-sti-direct.v1.
   Closed-form IEC 60268-16:2020 STIPA reference:
   7x2 STIPA modulation matrix, sent depth 0.55, Annex A TI mapping (+/-15 dB),
   per-band 2-modulator MTI, and Table A.1 alpha/beta combination. *)

Off[General::munfl];
sr = 24000.;
stipaModFreqs = {
  {1.6, 8.0},
  {1.0, 5.0},
  {0.63, 3.15},
  {2.0, 10.0},
  {1.25, 6.25},
  {0.8, 4.0},
  {2.5, 12.5}
};
centers = {125., 250., 500., 1000., 2000., 4000., 8000.};
alpha = {0.085, 0.127, 0.230, 0.233, 0.309, 0.224, 0.173};
beta = {0.085, 0.078, 0.065, 0.011, 0.047, 0.095};
sentDepth = 0.55;

ti[m_] := If[m <= 0., 0., If[m >= 1., 1., (Clip[10. Log10[m/(1. - m)], {-15., 15.}] + 15.)/30.]];
combine[mti_] := Clip[
  alpha . mti - Sum[beta[[k]] Sqrt[mti[[k]] mti[[k + 1]]], {k, 1, 6}],
  {0., 1.}
];
analyticMtf[fm_, rt60_] := Module[{a = N[6. Log[10.]/rt60, 16]},
  1./Sqrt[1. + (2. Pi fm/a)^2.]
];

entry[name_, rt60_] := Module[{mtf, tiss, mti, sti},
  mtf = Map[analyticMtf[#, rt60] &, stipaModFreqs, {2}];
  tiss = Map[ti, mtf, {2}];
  mti = Map[Mean, tiss];
  sti = combine[mti];
  <|
    "name" -> name,
    "rt60_s" -> N[rt60, 16],
    "mtf" -> N[mtf, 16],
    "transmission_indices" -> N[tiss, 16],
    "mti" -> N[mti, 16],
    "sti" -> N[sti, 16]
  |>
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.rir-sti-direct.v1",
  "sample_rate_hz" -> sr,
  "sent_depth" -> sentDepth,
  "modulation_frequencies_hz" -> N[stipaModFreqs, 16],
  "octave_centers_hz" -> N[centers, 16],
  "alpha" -> N[alpha, 16],
  "beta" -> N[beta, 16],
  "entries" -> {entry["rt60_0.4", 0.4], entry["rt60_0.8", 0.8]}
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
