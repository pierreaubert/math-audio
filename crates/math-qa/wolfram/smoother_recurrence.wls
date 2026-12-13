(* math-qa case math-qa.smoother-recurrence.v1.
   One-pole parameter smoother: advancing n samples from `current`
   toward `target` gives target + coeff^n (current - target) with
   coeff = Exp[-1/(tau fs)]. Advancing zero samples is the identity. *)

Off[General::munfl];
tauSeconds = 0.010;
sampleRate = 48000.;
coeff = Exp[-1./(tauSeconds sampleRate)];
current0 = 0.;
target = 1.;
afterN[n_] := target + coeff^n (current0 - target);

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.smoother-recurrence.v1",
  "time_ms" -> 10.,
  "sample_rate_hz" -> sampleRate,
  "values" -> <|
    "n0" -> N[afterN[0], 16],
    "n1" -> N[afterN[1], 16],
    "n10" -> N[afterN[10], 16],
    "n480" -> N[afterN[480], 16]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
