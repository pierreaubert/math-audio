(* math-qa case math-qa.dsp-dynamics-nan-peak.v1.
   DynamicsCore sidechain & peak detection sanitization:
   - Finite inputs pass through SidechainFilterMode::Off unchanged and Peak detection returns Abs[x].
   - Non-finite inputs (NaN, +Inf, -Inf) sanitize to 0.0 in both Off sidechain filter and Peak detector,
     preventing NaN/Inf propagation into calculate_gain_reduction / envelope / audio path. *)

Off[General::munfl];
finiteInputs = {-0.75, -0.25, 0., 0.5, 1.25};
expectedOffFinite = finiteInputs;
expectedPeakFinite = Abs /@ finiteInputs;
expectedSanitized = 0.;

(* Gain reduction after sanitized peak=0.0 (-120 dB) in Compress(-20 dB, 4:1, hard) and Expand(-20 dB, 4:1, hard, range 40 dB) *)
compGrAtSilence = 0.;
expAttenAtSilence = 40.;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-dynamics-nan-peak.v1",
  "finite_inputs" -> finiteInputs,
  "expected_off_finite" -> expectedOffFinite,
  "expected_peak_finite" -> expectedPeakFinite,
  "expected_sanitized" -> expectedSanitized,
  "comp_gr_at_silence_db" -> compGrAtSilence,
  "exp_atten_at_silence_db" -> expAttenAtSilence
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
