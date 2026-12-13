(* math-qa case math-qa.rir-multi-slope.v1.
   Closed-form Schroeder EDC for a coupled-volume double-slope exponential decay
   with stationary noise floor (Gotz, Schlecht & Valimaki 2022-2025).
   Used to verify estimate_multi_slope_decay accuracy, scale invariance (1e-15),
   and short-tail safety (N = 10). *)

tau1 = 0.25;
amp1 = 0.65;
tau2 = 1.60;
amp2 = 0.30;
noiseAmp = 0.05;
dur = 3.0;
ln1e6 = N[6 Log[10], 16];
r1 = ln1e6 / tau1;
r2 = ln1e6 / tau2;
noiseRate = noiseAmp / dur;

edc[t_] := Module[{t1, t2},
  t1 = (Exp[-r1 t] - Exp[-r1 dur]) / (1 - Exp[-r1 dur]);
  t2 = (Exp[-r2 t] - Exp[-r2 dur]) / (1 - Exp[-r2 dur]);
  amp1 t1 + amp2 t2 + noiseAmp (dur - t) / dur
];

probeTimes = {0.0, 0.25, 0.5, 1.0, 2.0};
probeEdc = N[Map[edc, probeTimes], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.rir-multi-slope.v1",
  "sample_rate_hz" -> 16000.0,
  "duration_s" -> dur,
  "tau1_s" -> tau1,
  "amp1" -> amp1,
  "tau2_s" -> tau2,
  "amp2" -> amp2,
  "noise_amp" -> noiseAmp,
  "noise_floor_rate" -> N[noiseRate, 16],
  "probe_times_s" -> probeTimes,
  "probe_edc" -> probeEdc,
  "tiny_scale" -> 1.0*^-15
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
