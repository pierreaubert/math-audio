(* math-qa case math-qa.dsp-reflect-pad-convolve.v1.
   Exact mirror-reflection padding (NumPy 'reflect' mode, periodic boundary
   reflection without repeating edge elements) including pad >= len, len = 1,
   len = 0, and FFT linear convolution ('same' slice). *)

reflectIndex[d_Integer, len_Integer] := Module[{period, m},
  period = 2 (len - 1);
  m = Mod[d, period];
  If[m >= len, period - m, m]
];

reflectPad[arr_List, pad_Integer] := Module[{len = Length[arr], prefix, suffix},
  If[len == 0, Return[{}]];
  If[len == 1, Return[ConstantArray[arr[[1]], 1 + 2 pad]]];
  prefix = Table[arr[[reflectIndex[d, len] + 1]], {d, pad, 1, -1}];
  suffix = Table[arr[[(len - 1) - reflectIndex[d, len] + 1]], {d, 1, pad}];
  Join[prefix, arr, suffix]
];

convSame[inp_List, ker_List] := Module[{full, start, len = Length[inp], m = Length[ker]},
  full = ListConvolve[ker, inp, {1, -1}, 0];
  start = Quotient[m - 1, 2] + 1;
  Take[full, {start, start + len - 1}]
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dsp-reflect-pad-convolve.v1",
  "reflect_2_pad2" -> N[reflectPad[{0, 1}, 2], 16],
  "reflect_2_pad5" -> N[reflectPad[{0, 1}, 5], 16],
  "reflect_3_pad4" -> N[reflectPad[{10, 20, 30}, 4], 16],
  "reflect_1_pad3" -> N[reflectPad[{42}, 3], 16],
  "reflect_4_pad0" -> N[reflectPad[{1, 2, 3, 4}, 0], 16],
  "reflect_0_pad2" -> N[reflectPad[{}, 2], 16],
  "conv_smooth" -> N[convSame[{1, 2, 3, 4, 5}, {0.25, 0.5, 0.25}], 16],
  "conv_short_in" -> N[convSame[{2}, {3, 4, 5}], 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
