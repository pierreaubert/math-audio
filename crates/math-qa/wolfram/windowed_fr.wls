(* math-qa case math-qa.windowed-fr.v1.
   The DFT of an impulse response is a transfer function,
   H[k] = Sum_n h[n] Exp[-I w_k n], with no 1/N factor: a unit
   delta reads exactly 0 dB at every bin for any FFT size
   (zero-padding interpolates, it must not rescale), and a delta
   of amplitude a reads 20 Log10[a] dB. *)

Off[General::munfl];
deltaMagDb[a_] := 20. Log10[Abs[a]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.windowed-fr.v1",
  "values" -> <|
    "unit_delta_db" -> N[deltaMagDb[1.], 16],
    "half_delta_db" -> N[deltaMagDb[0.5], 16]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
