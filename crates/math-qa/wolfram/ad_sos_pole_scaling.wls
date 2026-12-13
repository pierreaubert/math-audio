(* math-qa case math-qa.ad-sos-pole-scaling.v1.
   Independent symbolic Wolfram oracle for SosFilter pole-stability validation
   and forward/backward output on 10^20-scaled stable f32 SOS coefficients. *)

Off[General::munfl];

nfft = 16;
nBins = nfft/2 + 1;
scale = 10^20;
bBase = {1, 1/2, 1/4};
aBase = {1, -1/2, 1/4};

poles = z /. Solve[aBase[[1]] * z^2 + aBase[[2]] * z + aBase[[3]] == 0, z];
maxPoleMod = N[Max[Abs[poles]], 16];

zInv[bin_] := Which[
  bin == 0, 1,
  bin == nfft/2, -1,
  True, Exp[-I * 2 * Pi * bin / nfft]
];

x = Table[Cos[1/4 * k] + I * If[k == 0 || k == 8, 0, Sin[7/20 * k]], {k, 0, nBins - 1}];
bPoly[k_] := scale * (bBase[[1]] + bBase[[2]] * zInv[k] + bBase[[3]] * zInv[k]^2);
aPoly[k_] := scale * (aBase[[1]] + aBase[[2]] * zInv[k] + aBase[[3]] * zInv[k]^2);
h[k_] := bPoly[k] / aPoly[k];
y = Table[h[k] * x[[k + 1]], {k, 0, nBins - 1}];

(* With G = 1 + 0 I, dL/db_t = Sum_k Re[X_k * z_k^{-t} / A_k] *)
gradB = Table[
  N[Total[Table[Re[x[[k + 1]] * zInv[k]^t / aPoly[k]], {k, 0, nBins - 1}]], 16],
  {t, 0, 2}
];
gradA = Table[
  N[Total[Table[Re[-x[[k + 1]] * bPoly[k] * zInv[k]^t / (aPoly[k]^2)], {k, 0, nBins - 1}]], 16],
  {t, 0, 2}
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-sos-pole-scaling.v1",
  "nfft" -> nfft,
  "scale" -> N[scale, 16],
  "b_base" -> N[bBase, 16],
  "a_base" -> N[aBase, 16],
  "max_pole_modulus" -> maxPoleMod,
  "x_re_im" -> ({N[Re[#], 16], N[Im[#], 16]} & /@ x),
  "y_re_im" -> ({N[Re[#], 16], N[Im[#], 16]} & /@ y),
  "grad_b" -> gradB,
  "grad_a" -> gradA
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
