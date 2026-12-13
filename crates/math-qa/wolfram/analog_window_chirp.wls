(* math-qa case math-qa.analog-window-chirp.v1.
   Exact closed-form periodic window coherent gains for N = 1..4 and
   regularized frequency-domain deconvolution for N = 1 and N = 16. *)

Off[General::munfl];

winVal["Rectangular", k_, n_] := 1;
winVal["Hann", k_, n_] := If[n <= 1, 1, 1/2 - (1/2) Cos[2 Pi k / n]];
winVal["Blackman", k_, n_] := If[n <= 1, 1, 42/100 - (1/2) Cos[2 Pi k / n] + (8/100) Cos[4 Pi k / n]];
winVal["FlatTop", k_, n_] := If[n <= 1, 1,
  0.21557895`30 - 0.41663158`30 Cos[2 Pi k / n] + 0.27726316`30 Cos[4 Pi k / n]
  - 0.083578947`30 Cos[6 Pi k / n] + 0.006947368`30 Cos[8 Pi k / n]];

coherentGain[w_, n_] := Mean[Table[winVal[w, k, n], {k, 0, n - 1}]];

smallNCases = Flatten[Table[
  <|
    "window" -> w,
    "n" -> n,
    "coherent_gain" -> N[coherentGain[w, n], 16],
    "dc_amplitude" -> 1.0
  |>,
  {w, {"Rectangular", "Hann", "Blackman", "FlatTop"}},
  {n, 1, 4}
]];

(* Regularized deconvolution for N = 1: recording = {2}, stimulus = {1} *)
reg1 = 10^-6;
deconvN1 = N[2 / (1 + reg1), 16];

(* Regularized deconvolution for N = 16: stimulus = unit impulse at 0, recording = 2 * impulse delayed by 3 *)
n16 = 16;
x16 = Prepend[ConstantArray[0, n16 - 1], 1];
y16 = ReplacePart[ConstantArray[0, n16], 4 -> 2];
X16 = Fourier[x16, FourierParameters -> {1, -1}];
Y16 = Fourier[y16, FourierParameters -> {1, -1}];
peakPow16 = Max[Abs[X16]^2];
reg16 = peakPow16 * 10^-6;
H16 = Y16 Conjugate[X16] / (Abs[X16]^2 + reg16);
ir16 = Re[InverseFourier[H16, FourierParameters -> {1, -1}]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.analog-window-chirp.v1",
  "small_n" -> smallNCases,
  "deconv_n1_ir0" -> deconvN1,
  "deconv_n16_ir" -> N[ir16, 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
