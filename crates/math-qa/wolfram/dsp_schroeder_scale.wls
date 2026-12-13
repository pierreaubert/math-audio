(* math-qa case math-qa.dsp-schroeder-scale.v1.
   Exact RT60 of a scaled exponential decay h(t) = A Exp[-alpha t]
   where alpha = 3 Log[10] / T60, across scales A = 10^-24, 1, 10^20.
   Schroeder backward energy E(t) is proportional to A^2 Exp[-2 alpha t],
   so T60 is strictly invariant to A. *)

t60 = 1/2;
fs = 48000;
nTotal = 96000;
alpha = 3 Log[10]/t60;
r = Exp[-2 alpha/fs];

(* Discrete finite-horizon Schroeder decay in dB *)
decayDb[n_] := 10 Log10[(r^n - r^nTotal)/(1 - r^nTotal)];
iStart = Ceiling[Log[10^(-5/10) (1 - r^nTotal) + r^nTotal]/Log[r]];
iEnd = Ceiling[Log[10^(-35/10) (1 - r^nTotal) + r^nTotal]/Log[r]];
pts = Table[{N[(k - iStart)/fs, 16], N[decayDb[k], 16]}, {k, iStart, iEnd}];
fit = LinearModelFit[pts, x, x];
slope = Coefficient[fit["BestFit"], x, 1];
rt60Discrete = -60/slope;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-schroeder-scale.v1",
  "t60_exact_s" -> N[t60, 16],
  "t60_discrete_s" -> N[rt60Discrete, 16],
  "scales" -> {1.*^-24, 1.0, 1.*^20}
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
