(* Oracle: Effective sweep duration (active non-padding span) across
   unity (1.0), tiny (1e-7), and denormal (1e-30) amplitudes. *)

makeDurationCase[id_, fs_, lead_, active_, trail_, amp_] := <|
  "id" -> id,
  "sample_rate" -> fs,
  "lead_zeros" -> lead,
  "active_samples" -> active,
  "trail_zeros" -> trail,
  "amp" -> N[amp, 16],
  "expected_duration_seconds" -> N[active / fs, 16]
|>;

cases = {
  makeDurationCase["unity_48k", 48000, 1200, 24000, 600, 1.0],
  makeDurationCase["tiny_1e_7_48k", 48000, 1200, 24000, 600, 10^-7],
  makeDurationCase["denormal_1e_30_44k1", 44100, 500, 4410, 300, 10^-30],
  makeDurationCase["tiny_1e_7_96k", 96000, 0, 9600, 1000, 10^-7]
};

out = <|"case" -> "math-qa.dsp-sweep-duration.v1", "cases" -> cases|>;
Print[ExportString[out, "RawJSON", "Compact" -> True]];
