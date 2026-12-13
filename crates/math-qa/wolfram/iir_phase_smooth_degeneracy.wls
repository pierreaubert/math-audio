(* math-qa case math-qa.iir-phase-smooth-degeneracy.v1.
   Group-delay phase smoothing on degenerate frequency grids:
   1. Descending/unsorted frequencies for a pure 1 ms delay phi(f) = -2 Pi tau f
      with step <= 200 Hz (so |delta phi| <= 1.26 < Pi, no unwrap aliasing):
      group delay is constant tau everywhere, so smoothing preserves exact
      linear phase -2 Pi tau f regardless of input order.
   2. Duplicate frequency points with small phase perturbation: group delay
      must bridge across duplicate frequencies instead of dividing by MIN_DF = 1e-9.
   3. DC-inclusive grid with non-finite phase at DC (NaN / Inf at freqs[[1]] == 0):
      valid positive frequencies {100, 200, 400, 800} must remain finite and
      preserve exact linear delay phase -2 Pi tau f without prefix-sum poisoning. *)

Off[General::munfl];
tau = 0.001;
descFreqs = {800., 600., 400., 200., 100.};
descPhase = (-2. Pi tau # & /@ descFreqs);

dupFreqs = {100., 100., 200., 400., 600.};
dupIdealPhase = (-2. Pi tau # & /@ dupFreqs);

dcPosFreqs = {100., 200., 400., 800.};
dcPosPhase = (-2. Pi tau # & /@ dcPosFreqs);

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.iir-phase-smooth-degeneracy.v1",
  "tau_s" -> tau,
  "desc_freqs_hz" -> descFreqs,
  "desc_phase_rad" -> (N[#, 16] & /@ descPhase),
  "expected_desc_rad" -> (N[#, 16] & /@ descPhase),
  "dup_freqs_hz" -> dupFreqs,
  "expected_dup_ideal_rad" -> (N[#, 16] & /@ dupIdealPhase),
  "dc_pos_freqs_hz" -> dcPosFreqs,
  "expected_dc_pos_rad" -> (N[#, 16] & /@ dcPosPhase)
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
