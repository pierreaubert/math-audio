(* math-qa case math-qa.phase-interp.v1.
   Unwrapped phase (the output of group-delay smoothing) must be
   interpolated log-linearly in frequency, preserving winding:
   phi(f) = phi_lo + t (phi_hi - phi_lo) with t linear in Log[f].
   Chord interpolation through Exp[I phi] instead takes the short
   arc and is off by Pi for the 1 ms delay below. Log-linear is the
   crate's interpolation scheme; a pure delay is linear in f, so on
   sparse grids this is an approximation between source points. *)

Off[General::munfl];
srcFreqs = {100., 1000.};
tau = 0.001;
srcPhase = (-2. Pi tau # & /@ srcFreqs);
target = Sqrt[100. 1000.];
t = (Log[target] - Log[srcFreqs[[1]]])/(Log[srcFreqs[[2]]] - Log[srcFreqs[[1]]]);

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.phase-interp.v1",
  "src_freqs_hz" -> srcFreqs,
  "src_phase_rad" -> (N[#, 16] & /@ srcPhase),
  "target_hz" -> N[target, 16],
  "expected_rad" -> N[srcPhase[[1]] + t (srcPhase[[2]] - srcPhase[[1]]), 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
