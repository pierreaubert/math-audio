(* Oracle: Hansen (2016) CMA-ES strategy parameters and h_sigma stall-protection
   normalisation after an IPOP restart (n = 2, lambda = 30, mu = 1).
   On restart generation g = 0 (right after p_sigma is reset to 0),
   hsig_den = Sqrt[1 - (1 - cs)^(2*(g + 1))] * chi_n, NOT the cumulative nit. *)

n = 2;
lambda = 30;
mu = 1;
rawW = Table[Log[mu + 1/2] - Log[i], {i, 1, mu}];
weights = rawW / Total[rawW];
mueff = 1 / Total[weights^2];
cc = (4 + mueff/n) / (n + 4 + 2*mueff/n);
cs = (mueff + 2) / (n + mueff + 5);
c1 = 2 / ((n + 13/10)^2 + mueff);
cmu = Min[1 - c1, 2*(mueff - 2 + 1/mueff) / ((n + 2)^2 + mueff)];
damps = 1 + 2*Max[0, Sqrt[(mueff - 1)/(n + 1)] - 1] + cs;
chiN = Sqrt[n] * (1 - 1/(4*n) + 1/(21*n^2));
hsigFactor = 14/10 + 2/(n + 1);
hsigThresh[g_] := Sqrt[1 - (1 - cs)^(2*(g + 1))] * chiN * hsigFactor;

out = <|
  "case" -> "math-qa.cmaes-ipop-hsig.v1",
  "n" -> n,
  "lambda" -> lambda,
  "mu" -> mu,
  "weights" -> N[weights, 16],
  "mueff" -> N[mueff, 16],
  "cc" -> N[cc, 16],
  "cs" -> N[cs, 16],
  "c1" -> N[c1, 16],
  "cmu" -> N[cmu, 16],
  "damps" -> N[damps, 16],
  "chi_n" -> N[chiN, 16],
  "hsig_threshold_g0" -> N[hsigThresh[0], 16],
  "hsig_threshold_g25" -> N[hsigThresh[25], 16]
|>;

Print[ExportString[out, "RawJSON", "Compact" -> True]];
