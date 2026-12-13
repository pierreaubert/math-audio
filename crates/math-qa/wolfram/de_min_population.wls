(* math-qa case math-qa.de-min-population.v1.
   Storn & Price DE mutation needs its index set distinct and
   different from the target i: rand/2 draws 5 such indices and
   best/2 draws 4, so the population NP must satisfy NP >= 6 and
   NP >= 5 respectively. All /1 strategies need at most 3, hence
   the global NP >= 4. Smaller populations cannot form the mutant
   at all and must be rejected, never silently reuse an index. *)

Off[General::munfl];
minPop[distinctNeeded_] := distinctNeeded + 1;

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.de-min-population.v1",
  "min_population" -> <|
    "rand2" -> minPop[5],
    "best2" -> minPop[4],
    "rand1" -> Max[4, minPop[3]],
    "best1" -> Max[4, minPop[2]]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
