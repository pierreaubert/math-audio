(* math-qa case math-qa.third-octave-partition.v1.
   Third-octave bands on the nominal ISO centres must partition the
   spectrum: with geometric-mean boundaries between adjacent centres
   (outer edges at fc 2^(+-1/6)) every FFT bin lands in exactly one
   band, so a flat per-bin spectrum (a delta) gives band powers
   proportional to band width, and equal-energy tones keep equal
   total band energy wherever they sit -- including between the
   nominal skirts of two centres. *)

Off[General::munfl];
centers = {100., 125., 160., 200., 250., 315., 400., 500., 630., 800., 1000., 1250., 1600., 2000., 2500., 3150., 4000., 5000., 6300., 8000., 10000.};
edges = Join[{First[centers]/2.^(1/6.)},
  Table[Sqrt[centers[[i]] centers[[i + 1]]], {i, Length[centers] - 1}],
  {Last[centers] 2.^(1/6.)}];
widths = Table[edges[[i + 1]] - edges[[i]], {i, Length[centers]}];
flatDb = 10. Log10[widths/Max[widths]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.third-octave-partition.v1",
  "centers_hz" -> centers,
  "flat_spectrum_band_db" -> (N[#, 16] & /@ flatDb),
  "gap_tone_hz" -> N[Sqrt[1250. 1600.], 16],
  "ref_tone_hz" -> 1000.
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
