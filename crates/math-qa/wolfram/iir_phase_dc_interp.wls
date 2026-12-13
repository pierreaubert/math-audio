(* math-qa case math-qa.iir-phase-dc-interp.v1.
   Phase interpolation on DC-inclusive frequency grids (src_freqs[[1]] == 0):
   - Targets in (0, src_freqs[[2]]) clamp to src_phase[[1]] (matching log-space
     interpolation in fir_design, avoiding Log[0] = -Infinity -> Infinity/Infinity = Indeterminate).
   - Targets in (src_freqs[[2]], src_freqs[[3]]) interpolate log-linearly (or via
     complex chord in [-Pi, Pi]).
   - Kirkeby excess-phase correction with DC-inclusive meas_freqs on a flat
     0 dB / 0 deg reference yields a delta tap at center with exact Kirkeby gain
     1 / (1 + beta^2) where beta = 1 / (2 * 10^(15/20)). *)

Off[General::munfl];
srcFreqs = {0., 100., 1000.};
srcPhase = {0., -Pi/4., -3.*Pi/4.};
targetDc = 50.;
targetMid = Sqrt[100.*1000.];

(* Log-midpoint complex chord and unwrapped value at targetMid *)
tMid = (Log[targetMid] - Log[srcFreqs[[2]]])/(Log[srcFreqs[[3]]] - Log[srcFreqs[[2]]]);
zLo = {Cos[srcPhase[[2]]], Sin[srcPhase[[2]]]};
zHi = {Cos[srcPhase[[3]]], Sin[srcPhase[[3]]]};
zMid = zLo + tMid (zHi - zLo);
expectedComplexMid = ArcTan[zMid[[1]], zMid[[2]]];
expectedUnwrappedMid = srcPhase[[2]] + tMid (srcPhase[[3]] - srcPhase[[2]]);

(* Exact Kirkeby flat 0 dB / 0 deg center tap with Rectangular window *)
maxBoostLinear = 10^(15/20);
beta = 1/(2 maxBoostLinear);
kirkebyFlatTap = 1/(1 + beta^2);

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.iir-phase-dc-interp.v1",
  "src_freqs_hz" -> srcFreqs,
  "src_phase_rad" -> (N[#, 16] & /@ srcPhase),
  "target_dc_hz" -> targetDc,
  "target_mid_hz" -> N[targetMid, 16],
  "expected_dc_rad" -> N[srcPhase[[1]], 16],
  "expected_complex_mid_rad" -> N[expectedComplexMid, 16],
  "expected_unwrapped_mid_rad" -> N[expectedUnwrappedMid, 16],
  "expected_kirkeby_flat_center_tap" -> N[kirkebyFlatTap, 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
