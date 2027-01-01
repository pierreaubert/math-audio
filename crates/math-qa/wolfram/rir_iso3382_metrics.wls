(* math-qa case math-qa.rir-iso3382-metrics.v1.
   Closed-form ISO 3382 metrics (EDT, T20, T30, C50, C80, D50, Ts) for pure
   exponential energy decay E(t) = exp(-6 ln(10) t / T60), plus the Abel-Huang
   (2006) Gaussian echo-density normalization constant erfc(1/sqrt(2)). *)

Off[General::munfl];
sr = 48000.;

roomMetrics[t60_] := Module[{lam, d50, c50, c80, ts},
  lam = 6 Log[10] / t60;
  d50 = Integrate[Exp[-lam t], {t, 0, 1/20}] / Integrate[Exp[-lam t], {t, 0, Infinity}];
  c50 = 10 Log10[d50 / (1 - d50)];
  c80 = 10 Log10[
    Integrate[Exp[-lam t], {t, 0, 2/25}] / Integrate[Exp[-lam t], {t, 2/25, Infinity}]
  ];
  ts = Integrate[t Exp[-lam t], {t, 0, Infinity}] / Integrate[Exp[-lam t], {t, 0, Infinity}];
  <|
    "t60_s" -> N[t60, 16],
    "edt_s" -> N[t60, 16],
    "t20_s" -> N[t60, 16],
    "t30_s" -> N[t60, 16],
    "d50" -> N[d50, 16],
    "c50_db" -> N[c50, 16],
    "c80_db" -> N[c80, 16],
    "ts_s" -> N[ts, 16]
  |>
];

abelHuangErfc = N[Erfc[1/Sqrt[2]], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.rir-iso3382-metrics.v1",
  "sample_rate_hz" -> sr,
  "short_room" -> roomMetrics[3/5],
  "long_room" -> roomMetrics[6/5],
  "decay_tolerance" -> 5.*^-3,
  "clarity_db_tolerance" -> 0.05,
  "definition_tolerance" -> 2.*^-3,
  "ts_tolerance" -> 5.*^-3,
  "abel_huang_erfc" -> abelHuangErfc,
  "mixing_transition_ms" -> 20.,
  "mixing_time_ms_tolerance" -> 10.
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
