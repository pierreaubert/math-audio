(* math-qa case math-qa.smooth-response.v1.
   Fractional-octave smoothing is the arithmetic mean of the paired
   values whose frequencies lie in [fc/r, fc r], r = 2^(octaves/2).
   With octaves = 0 (or mismatched slice lengths) the contract is:
   return exactly the paired prefix of values, unchanged. *)

Off[General::munfl];
freqs = Table[100. 2.^(k/2.), {k, 0, 8}];
values = Table[N[k], {k, 0, 8}];
ratio = Sqrt[2.];
smoothAt[i_] := Module[{fc = freqs[[i]], sel},
  sel = Select[Range[Length[freqs]], fc/ratio <= freqs[[#]] <= fc ratio &];
  Mean[values[[sel]]]
];

mismatchFreqs = {100., 200., 400., 800., 1600.};
mismatchValues = {0., 1., 2., 3., 4., 5., 6., 7., 8.};

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.smooth-response.v1",
  "freqs" -> freqs,
  "values" -> values,
  "smoothed_1oct" -> (N[smoothAt[#], 16] & /@ Range[Length[freqs]]),
  "mismatch_values" -> mismatchValues,
  "mismatch_freq_count" -> Length[mismatchFreqs],
  "mismatch_expected" -> Take[mismatchValues, Length[mismatchFreqs]]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
