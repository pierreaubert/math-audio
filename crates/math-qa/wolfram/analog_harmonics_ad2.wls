(* math-qa case math-qa.analog-harmonics-ad2.v1.
   Independent Wolfram oracle for HarmonicModel (AntiAliasing::Adaa2):
   Evaluates exact ADAA2 tent-kernel integrals for u = tanh(x),
   T2(u) = 2*u^2 - 1, T3(u) = 4*u^3 - 3*u followed by the 20 Hz DcBlocker
   at fs = 48000 Hz, with h2_db = -120 dB, h3_db = +12 dB.
   Includes the near-zero transition [10^-13, 1.0001*10^-4] that exposes
   dilog_neg small-argument cancellation in third_harmonic_ad2. *)

Off[General::munfl];

fs = 48000;
h2 = 10^(-120/20);
h3 = 10^(12/20);
dcCoeff = Exp[-2*Pi*20/fs];

fBase[x_] := Tanh[x];
fSecond[x_] := 2*Tanh[x]^2 - 1;
fThird[x_] := 4*Tanh[x]^3 - 3*Tanh[x];

adaa2Seq[fn_, inputs_] := Module[
  {xPrev = 0, prevTail, out = {}, x, delta, lead, tail},
  prevTail = (1/2) * fn[0];
  Do[
    x = SetPrecision[inputs[[k]], 35];
    delta = x - xPrev;
    If[Abs[delta] < 10^-4,
      lead = (1/2) * fn[(2*xPrev + x)/3];
      tail = (1/2) * fn[(xPrev + 2*x)/3];,
      lead = NIntegrate[(1 - t) * fn[xPrev + t*delta], {t, 0, 1}, WorkingPrecision -> 30, PrecisionGoal -> 20];
      tail = NIntegrate[t * fn[xPrev + t*delta], {t, 0, 1}, WorkingPrecision -> 30, PrecisionGoal -> 20];
    ];
    AppendTo[out, prevTail + lead];
    xPrev = x;
    prevTail = tail;,
    {k, 1, Length[inputs]}
  ];
  out
];

runHarmonicAdaa2[inputs_] := Module[
  {b, s, t, shaped, xp = 0, yp = 0, y, out = {}},
  b = adaa2Seq[fBase, inputs];
  s = adaa2Seq[fSecond, inputs];
  t = adaa2Seq[fThird, inputs];
  shaped = b + h2*s + h3*t;
  Do[
    y = shaped[[k]] - xp + dcCoeff * yp;
    xp = shaped[[k]];
    yp = y;
    AppendTo[out, N[y, 16]];,
    {k, 1, Length[inputs]}
  ];
  out
];

inSmall = {1.0*10^-13, 1.0001*10^-4, 2.0*10^-4, 0.0};
outSmall = runHarmonicAdaa2[inSmall];

inLarge = {0.0, 0.5, -0.5, 0.25};
outLarge = runHarmonicAdaa2[inLarge];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.analog-harmonics-ad2.v1",
  "sample_rate" -> fs,
  "h2_db" -> -120.0,
  "h3_db" -> 12.0,
  "cases" -> {
    <|"id" -> "small_transition", "inputs" -> inSmall, "outputs" -> outSmall|>,
    <|"id" -> "large_wave", "inputs" -> inLarge, "outputs" -> outLarge|>
  }
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
