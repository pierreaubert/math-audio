(* math-qa case math-qa.ad-fft-ifft-endpoints.v1.
   Independent Wolfram oracle for math-autodiff FFT/IFFT modules:
   1. Unnormalized RFFT -> Delay(tau=3) -> normalized IFFT at large scale (1e6)
      and f32 precision (tests DC/Nyquist trig-residual projection).
   2. Anti-aliased pipeline FftAntiAlias -> Delay(tau=3, decay=20 dB) -> IfftAntiAlias
      on a multi-tone signal (verifying causal shift y[t] = x[t-3] for t >= 3 and
      gamma^N-attenuated wraparound for t < 3, plus DC/Nyquist projection).
   3. Exact FftAntiAlias / IfftAntiAlias envelope weights at N=4096, decay=60 dB. *)

Off[General::munfl];

(* 1. Large-scale delayed impulse *)
nfft1 = 16;
tau1 = 3.;
scale1 = 1000000.;
imp1 = Table[If[t == 1, scale1, 0.], {t, 0, nfft1 - 1}];
expectedImpOut1 = Table[If[t == 4, scale1, 0.], {t, 0, nfft1 - 1}];

(* 2. Anti-aliased FftAntiAlias -> Delay -> IfftAntiAlias *)
nfft2 = 16;
decayDb2 = 20.;
tau2 = 3;
gamma2 = 10^(-decayDb2 / (20 * nfft2));
x2 = Table[N[Cos[0.3 * t] + 0.5 * Sin[0.7 * t], 16], {t, 0, nfft2 - 1}];
wFwd2 = Table[N[gamma2^t, 16], {t, 0, nfft2 - 1}];
wInv2 = Table[N[gamma2^(-t), 16], {t, 0, nfft2 - 1}];
xw2 = x2 * wFwd2;
spec2 = Fourier[xw2, FourierParameters -> {1, -1}][[1 ;; nfft2/2 + 1]];
delayedSpec2 = Table[spec2[[k + 1]] * (gamma2^tau2) * Exp[-I * 2 * Pi * k * tau2 / nfft2], {k, 0, nfft2/2}];
expectedAaOut2 = Table[
  If[t >= tau2,
    x2[[t - tau2 + 1]],
    (gamma2^nfft2) * x2[[t - tau2 + nfft2 + 1]]
  ],
  {t, 0, nfft2 - 1}
];

(* 3. Anti-aliasing envelope weights for N=4096, decay=60 dB *)
nfft3 = 4096;
decayDb3 = 60.;
indices3 = {0, 1024, 2048, 3072, 4095};
gamma3 = 10^(-decayDb3 / (20 * nfft3));
envFwd3 = Table[N[gamma3^t, 16], {t, indices3}];
envInv3 = Table[N[gamma3^(-t), 16], {t, indices3}];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-fft-ifft-endpoints.v1",
  "nfft1" -> nfft1,
  "tau1" -> tau1,
  "scale1" -> scale1,
  "expected_imp_out1" -> N[expectedImpOut1, 16],
  "nfft2" -> nfft2,
  "decay_db2" -> decayDb2,
  "tau2" -> tau2,
  "x2" -> N[x2, 16],
  "expected_aa_spec2_re_im" -> Table[{N[Re[z], 16], N[Im[z], 16]}, {z, spec2}],
  "expected_aa_out2" -> N[expectedAaOut2, 16],
  "nfft3" -> nfft3,
  "decay_db3" -> decayDb3,
  "indices3" -> indices3,
  "env_fwd3" -> envFwd3,
  "env_inv3" -> envInv3
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
