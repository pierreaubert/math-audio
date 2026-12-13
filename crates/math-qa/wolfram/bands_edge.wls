(* math-qa case math-qa.bands-edge.v1.
   Zero-phase (filtfilt) Butterworth HP+LP octave bandpass, order 4
   per side, fc = 250 Hz at fs = 48000 Hz. Single-pass magnitudes use
   the bilinear/prewarp closed form |B| = 1/Sqrt[1 + r^(2N)] with
   r the tan ratio to the band edge. Filtfilt squares the magnitude,
   so the impulse response peak is h[0] = (2/fs) Integrate[|B|^2]
   and its total energy is E = (2/fs) Integrate[|B|^4] (Parseval).
   For a delta at the very start of the record the retained energy
   must be the zero-extension share (E + h[0]^2) / (2 E) ~= 1/2 --
   odd reflection of a leading delta instead invents a step. *)

Off[General::munfl];
fs = 48000.;
fc = 250.;
order = 4;
fLow = fc 2.^(-1/2);
fHigh = fc 2.^(1/2);

butterLowMag[f_, edge_] := 1./Sqrt[1. + (Tan[Pi f/fs]/Tan[Pi edge/fs])^(2 order)];
butterHighMag[f_, edge_] := 1./Sqrt[1. + (Tan[Pi edge/fs]/Tan[Pi f/fs])^(2 order)];
magB[f_] := butterHighMag[f, fLow] butterLowMag[f, fHigh];

h0 = (2./fs) NIntegrate[magB[f]^2, {f, 0., fs/2.}, WorkingPrecision -> 24, MaxRecursion -> 24];
energy = (2./fs) NIntegrate[magB[f]^4, {f, 0., fs/2.}, WorkingPrecision -> 24, MaxRecursion -> 24];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.bands-edge.v1",
  "sample_rate_hz" -> fs,
  "center_hz" -> fc,
  "peak" -> N[h0, 16],
  "total_energy" -> N[energy, 16],
  "edge_energy_ratio" -> N[(energy + h0^2)/(2. energy), 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
