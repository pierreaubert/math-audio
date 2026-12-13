(* math-qa case math-qa.dsp-fdw-edge-cases.v1.
   Exact Morlet-kernel FDW energy scan for unit-scale and huge-scale (10^20)
   impulse responses: verifies +400 dB magnitude scaling and exact scale
   invariance of direct_energy_ratio without f32 Inf/Inf = NaN overflow. *)

Off[General::munfl];

sr = 48000.;
len = 2048;
directSample = 128;
reflSample = 128 + 480;
freq = 1000.;
cycles = 8.;
minWinMs = 3.;
maxWinMs = 500.;
hopFrac = 0.25;
gateWidth = 1.0;

unclampedMs = cycles / freq * 1000.;
winMs = Min[Max[unclampedMs, minWinMs], maxWinMs];
winSamples = Max[Round[winMs / 1000. * sr], 3];
If[EvenQ[winSamples], winSamples += 1];
sigmaSamples = Max[winSamples / 6., 1.];
halfSupport = Ceiling[3. * sigmaSamples];
hop = Max[Round[winSamples * hopFrac], 1];
directRadius = Round[halfSupport * gateWidth];

centers = Union[Join[Range[0, len - 1, hop], {directSample, len - 1}]];
omega = 2. Pi freq / sr;

morletPower[ir_, center_] := Module[{start, end, re = 0., im = 0., rel, x, w, ph},
  start = Max[0, center - halfSupport];
  end = Min[len - 1, center + halfSupport];
  Do[
    rel = idx - center;
    x = rel / sigmaSamples;
    w = Exp[-0.5 x^2];
    ph = -omega rel;
    re += ir[[idx + 1]] * w * Cos[ph];
    im += ir[[idx + 1]] * w * Sin[ph],
    {idx, start, end}
  ];
  re^2 + im^2
];

irUnit = ConstantArray[0., len];
irUnit[[directSample + 1]] = 1.0;
irUnit[[reflSample + 1]] = 0.5;

powersUnit = morletPower[irUnit, #] & /@ centers;
directPowerUnit = powersUnit[[First@FirstPosition[centers, directSample]]];
directEnergyUnit = Total[Pick[powersUnit, Abs[# - directSample] <= directRadius & /@ centers]];
totalEnergyUnit = Total[powersUnit];

ratioUnit = N[directEnergyUnit / totalEnergyUnit, 16];
magDbUnit = N[10. Log10[directPowerUnit], 16];
fullDbUnit = N[10. Log10[totalEnergyUnit], 16];

scale = 10.^20;
magDbHuge = N[magDbUnit + 20. Log10[scale], 16];
fullDbHuge = N[fullDbUnit + 20. Log10[scale], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-fdw-edge-cases.v1",
  "sample_rate_hz" -> sr,
  "ir_len" -> len,
  "direct_sample" -> directSample,
  "refl_sample" -> reflSample,
  "freq_hz" -> freq,
  "huge_scale" -> scale,
  "unit_magnitude_db" -> magDbUnit,
  "unit_full_energy_db" -> fullDbUnit,
  "unit_direct_energy_ratio" -> ratioUnit,
  "huge_magnitude_db" -> magDbHuge,
  "huge_full_energy_db" -> fullDbHuge,
  "huge_direct_energy_ratio" -> ratioUnit
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
