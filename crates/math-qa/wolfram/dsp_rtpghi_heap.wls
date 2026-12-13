(* Gate 4 Oracle: RTPGHI Cauchy-Riemann phase gradients & Prusa et al. (2017) Alg. 1
   heap propagation across:
   1. impulse_rising: Gaussian-windowed impulse approaching center (dPhi/df = -Pi*H/M)
   2. chirp_ridge: Gaussian chirp ridge sweeping k0=20.0 -> 20.5 (trapezoidal dPhi/dt)
   3. stationary_offbin: stationary Gaussian off-bin tone k0=20.5 (dPhi/dt) *)

mFFT = 256;
hHop = 64;
gamma = (25645/100000) * mFFT^2;
specSize = mFFT/2 + 1;

wrapPi[x_] := Mod[x + Pi, 2 Pi] - Pi;

(* 1. Impulse magnitudes for delta = {128, 64, 0} *)
impDeltas = {2*hHop, hHop, 0};
impFrames = Table[
  N[Table[Exp[-Pi * d^2 / gamma], {k, 0, specSize - 1}], 16],
  {d, impDeltas}
];
impExpectedDphiFreq = N[wrapPi[-Pi * hHop / mFFT], 16];

(* 2. Chirp ridge k0 = 20.0 -> 20.5 *)
chirpK0 = {20, 41/2};
chirpFrames = Table[
  N[Table[Exp[-Pi * gamma * ((k - k0)/mFFT)^2], {k, 0, specSize - 1}], 16],
  {k0, chirpK0}
];
chirpExpectedAdvance = N[wrapPi[2 * Pi * ((20 + 41/2)/2) * hHop / mFFT], 16];

(* 3. Stationary off-bin tone k0 = 20.5 *)
statFrames = Table[
  N[Table[Exp[-Pi * gamma * ((k - 41/2)/mFFT)^2], {k, 0, specSize - 1}], 16],
  {2}
];
statExpectedAdvance = N[wrapPi[2 * Pi * (41/2) * hHop / mFFT], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-rtpghi-heap.v1",
  "fft_size" -> mFFT,
  "hop_size" -> hHop,
  "impulse_frames" -> impFrames,
  "impulse_expected_dphi_freq" -> impExpectedDphiFreq,
  "chirp_frames" -> chirpFrames,
  "chirp_expected_advance_bin20" -> chirpExpectedAdvance,
  "stationary_frames" -> statFrames,
  "stationary_expected_advance" -> statExpectedAdvance
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
