(* math-qa case math-qa.dsp-spectrogram.v1.
   Exact peak-amplitude-calibrated dBFS 20 Log10[A] for bin-centered
   sinusoids (including huge scale A = 10^37 at W = 1024), plus exact
   display_spectrogram normalization at narrow dynamic range (2^-17 dB). *)

ampNorm = 1/4;
ampHuge = 10^37;
peakDb = -100;
dynRange = 2^-17;
lowDb = peakDb - dynRange;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-spectrogram.v1",
  "dbfs_quarter" -> N[20 Log10[ampNorm], 16],
  "dbfs_1e37" -> N[20 Log10[ampHuge], 16],
  "display_peak_norm" -> N[1 + (peakDb - peakDb)/dynRange, 16],
  "display_low_norm" -> N[1 + (lowDb - peakDb)/dynRange, 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
