(* math-qa case math-qa.dsp-ir-from-fr.wls.
   Exact inverse DFT of causal integer-sample delay H(f) = 10^(G/20) Exp[-I 2 Pi f tau]
   with tau = 12 / fs, peak-normalized to [-1, 1], across gains G = 0, +800, -1000 dB. *)

nFft = 1024;
delaySamples = 12;
hExact = Table[
  Re[Sum[Exp[-I 2 Pi k delaySamples/nFft] Exp[I 2 Pi k n/nFft], {k, 0, nFft - 1}]/nFft],
  {n, 0, nFft - 1}
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-ir-from-fr.v1",
  "delay_samples" -> delaySamples,
  "peak_value" -> N[hExact[[delaySamples + 1]], 16],
  "max_off_peak" -> N[Max[Abs[Delete[hExact, delaySamples + 1]]], 16],
  "gains_db" -> {0.0, 800.0, -1000.0}
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
