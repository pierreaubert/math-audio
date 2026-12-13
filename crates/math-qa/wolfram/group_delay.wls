(* math-qa case math-qa.group-delay.v1.
   Group delay of a pure delay tau is tau at every frequency:
   phi(f) = -2 Pi f tau, -dphi/dw = tau. On a sparse log grid the
   phase step between neighbours exceeds Pi at high frequencies
   (65 Hz steps at 20 kHz with tau = 10 ms is 234 degrees), so
   unwrapping there aliases; differentiation must happen on the
   dense FFT grid and the resulting delay resampled. *)

Off[General::munfl];
tauMs = 10.;
freqs = {200., 1000., 5000., 18729.};

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.group-delay.v1",
  "delay_ms" -> tauMs,
  "freqs_hz" -> freqs,
  "group_delay_ms" -> ConstantArray[N[tauMs, 16], Length[freqs]]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
