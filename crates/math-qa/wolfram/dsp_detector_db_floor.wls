(* math-qa case math-qa.dsp-detector-db-floor.v1.
   LevelDetector dB floor and RMS detection:
   - Amplitude-to-dB mapping with -120 dB floor is 20*Log10(lin) for lin > 10^-6
     and -120 dB for lin <= 10^-6, ensuring monotonicity across [0, Infinity).
   - RMS over window N of alternating {1, 0} is 1/Sqrt[2] (-3.0103 dB). *)

Off[General::munfl];
amps = {0., 10^-30, 10^-13, 10^-10, 10^-7, 10^-6, 0.1, 1., 10^6};
dbFloor[a_] := If[a <= 10^-6, -120., Max[-120., 20. Log[10, a]]];
expectedDb = N[dbFloor /@ amps, 16];
rmsAlt = N[1./Sqrt[2.], 16];
rmsAltDb = N[20. Log[10, rmsAlt], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-detector-db-floor.v1",
  "amplitudes" -> (N[#, 16] & /@ amps),
  "expected_db" -> expectedDb,
  "rms_alt_linear" -> rmsAlt,
  "rms_alt_db" -> rmsAltDb
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
