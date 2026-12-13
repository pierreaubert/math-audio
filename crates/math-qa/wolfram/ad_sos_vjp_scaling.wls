(* math-qa case math-qa.ad-sos-vjp-scaling.v1.
   Independent symbolic Wolfram oracle for SOS VJP & Jacobian under extreme
   coefficient scaling in f32:
   1. K=10 cascade with unnormalized 10^5 coefficients (num/den product overflow).
   2. K=2 cascade with subnormal 10^-39 numerator in section 0 (0 * inf = NaN).
   3. K=1 Jacobian dH/da with 10^20 denominator coefficients (a^2 overflow). *)

Off[General::munfl];

zInv[bin_, nfft_] := Which[
  bin == 0, 1,
  EvenQ[nfft] && bin == nfft/2, -1,
  True, Exp[-I * 2 * Pi * bin / nfft]
];

(* 1. K=10 cascade with 10^5 scaling *)
nfft1 = 16;
nBins1 = nfft1/2 + 1;
scale1 = 10^5;
b1Base = {1, 1/2, 1/4};
a1Base = {1, -2/5, 1/5};

x1 = Table[Cos[3/10 * k] + I * If[k == 0 || k == 8, 0, Sin[4/10 * k]], {k, 0, nBins1 - 1}];
g1 = Table[Sin[5/10 * k + 1/10] + I * If[k == 0 || k == 8, 0, Cos[6/10 * k]], {k, 0, nBins1 - 1}];

secB1[k_] := scale1 * (b1Base[[1]] + b1Base[[2]] * zInv[k, nfft1] + b1Base[[3]] * zInv[k, nfft1]^2);
secA1[k_] := scale1 * (a1Base[[1]] + a1Base[[2]] * zInv[k, nfft1] + a1Base[[3]] * zInv[k, nfft1]^2);
secH1[k_] := secB1[k] / secA1[k];

k10GradB = Table[
  N[Total[Table[
    Re[Conjugate[g1[[k + 1]]] * x1[[k + 1]] * secH1[k]^9 * (zInv[k, nfft1]^t / secA1[k])],
    {k, 0, nBins1 - 1}
  ]], 16],
  {t, 0, 2}
];
k10GradA = Table[
  N[Total[Table[
    Re[Conjugate[g1[[k + 1]]] * x1[[k + 1]] * (-secH1[k]^9 * secB1[k] * zInv[k, nfft1]^t / secA1[k]^2)],
    {k, 0, nBins1 - 1}
  ]], 16],
  {t, 0, 2}
];

(* 2. K=2 cascade with subnormal 10^-39 numerator in section 0 *)
nfft2 = 8;
nBins2 = nfft2/2 + 1;
b2Sec1 = {1/10, 1/20, 0};
a2Sec1 = {1, -3/10, 1/10};
h2Sec1[k_] := (b2Sec1[[1]] + b2Sec1[[2]] * zInv[k, nfft2]) /
              (a2Sec1[[1]] + a2Sec1[[2]] * zInv[k, nfft2] + a2Sec1[[3]] * zInv[k, nfft2]^2);
(* Gradient w.r.t. section 0 b_{0,0} with X=1, G=1, A0=1 is Sum_k Re[H_1(z_k)] *)
subnormalGradB0 = N[Total[Table[Re[h2Sec1[k]], {k, 0, nBins2 - 1}]], 16];

(* 3. K=1 Jacobian dH/da_0 with 10^20 denominator scaling *)
nfft3 = 8;
nBins3 = nfft3/2 + 1;
scale3 = 10^20;
b3 = {scale3, 0, 0};
a3 = {scale3, -2/5 * scale3, 1/5 * scale3};
dhDa0 = Table[
  Module[{aVal = a3[[1]] + a3[[2]] * zInv[k, nfft3] + a3[[3]] * zInv[k, nfft3]^2,
          bVal = b3[[1]]},
    Module[{v = -bVal / (aVal^2)},
      {N[Re[v], 16], N[Im[v], 16]}
    ]
  ],
  {k, 0, nBins3 - 1}
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-sos-vjp-scaling.v1",
  "k10_scaled" -> <|
    "nfft" -> nfft1,
    "scale" -> N[scale1, 16],
    "b_base" -> N[b1Base, 16],
    "a_base" -> N[a1Base, 16],
    "x_re_im" -> ({N[Re[#], 16], N[Im[#], 16]} & /@ x1),
    "g_re_im" -> ({N[Re[#], 16], N[Im[#], 16]} & /@ g1),
    "grad_b0" -> k10GradB,
    "grad_a0" -> k10GradA
  |>,
  "subnormal_b" -> <|
    "nfft" -> nfft2,
    "b0_tap0" -> 1.0*^-39,
    "b1" -> N[b2Sec1, 16],
    "a1" -> N[a2Sec1, 16],
    "grad_b0_tap0" -> subnormalGradB0
  |>,
  "large_a_jacobian" -> <|
    "nfft" -> nfft3,
    "scale" -> N[scale3, 16],
    "a_base" -> {1.0, -0.4, 0.2},
    "dh_da0_re_im" -> dhDa0
  |>
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
