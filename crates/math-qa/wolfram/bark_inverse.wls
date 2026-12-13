(* math-qa case math-qa.bark-inverse.v1.
   Exact inverse of Zwicker's Bark formula:
   z(f) = 13 ArcTan[0.00076 f] + 3.5 ArcTan[(f/7500)^2].
   For every f >= 0, bark_to_hz(hz_to_bark(f)) must recover f. *)

Off[General::munfl];
hzToBark[f_] := 13 ArcTan[76/100000 f] + 7/2 ArcTan[(f/7500)^2];

freqs = {0., 100., 1000., 4000., 10000., 12000., 13535., 18000.};
barks = N[hzToBark[#], 16] & /@ freqs;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.bark-inverse.v1",
  "freqs_hz" -> freqs,
  "barks" -> barks
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
