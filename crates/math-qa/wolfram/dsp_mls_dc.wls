(* Oracle: Exact periodic MLS deconvolution for order m = 16 (N = 2^16 - 1 = 65535)
   recovering both FIR taps and exact DC sum (Total[ir]) across unity, tiny, and huge scales.
   For bipolar MLS of length N, |X[0]|^2 = A^2 while |X[k]|^2 = (N + 1) A^2 for k != 0;
   over-regularizing with peak_power * 1e-6 attenuates DC by ~6.15% at m = 16. *)

genMls16[amp_] := Module[{n = 65535, state = 65535, tapMask, sig, outBit, fb},
  tapMask = BitOr[BitShiftLeft[1, 15], BitShiftLeft[1, 13], BitShiftLeft[1, 12], BitShiftLeft[1, 10]];
  sig = ConstantArray[0.0, n];
  Do[
    outBit = BitAnd[state, 1];
    sig[[i]] = If[outBit == 1, amp, -amp];
    fb = Mod[DigitCount[BitAnd[state, tapMask], 2, 1], 2];
    state = BitOr[BitAnd[BitShiftLeft[state, 1], 65535], fb],
    {i, 1, n}
  ];
  sig
];

mlsDeconvCheck[amp_, fir_] := Module[{n = 65535, x, y, xf, yf, hf, h},
  x = genMls16[amp];
  y = Total[Table[fir[[k]] * RotateRight[x, k - 1], {k, 1, Length[fir]}]];
  xf = Fourier[x, FourierParameters -> {1, -1}];
  yf = Fourier[y, FourierParameters -> {1, -1}];
  hf = yf * Conjugate[xf] / (Abs[xf]^2);
  h = Re[InverseFourier[hf, FourierParameters -> {1, -1}]];
  <|
    "amp" -> N[amp, 16],
    "fir" -> N[fir, 16],
    "dc_sum" -> N[Total[h], 16],
    "first_taps" -> N[Take[h, Length[fir]], 16]
  |>
];

fir = {0.5, -0.25, 0.75};
cases = {
  Join[<|"id" -> "m16_unity"|>, mlsDeconvCheck[0.5, fir]],
  Join[<|"id" -> "m16_tiny_1e_20"|>, mlsDeconvCheck[10^-20, fir]],
  Join[<|"id" -> "m16_huge_1e20"|>, mlsDeconvCheck[10^20, fir]]
};

out = <|"case" -> "math-qa.dsp-mls-dc.v1", "order" -> 16, "cases" -> cases|>;
Print[ExportString[out, "RawJSON", "Compact" -> True]];
