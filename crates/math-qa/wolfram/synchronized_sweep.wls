(* math-qa case math-qa.synchronized-sweep.v1.
   Novak (2015) synchronized swept-sine harmonic decomposition for
   memoryless polynomial y = g1 x + g2 x^2 + g3 x^3 with x = Sin[phi]:
     y = (g1 + 3/4 g3) Sin[phi] + (1/2 g2) - (1/2 g2) Cos[2 phi] - (1/4 g3) Sin[3 phi].
   The 2nd harmonic carries Cos[2 phi] = Sin[2 phi + Pi/2], so positive-frequency
   deconvolution requires multiplying even orders by -I to recover the real
   harmonic impulse h2 = -1/2 g2 and monomial branch g2. *)

Off[General::munfl];
g1 = 8/10; g2 = 1/2; g3 = -16/100;
poly = TrigReduce[g1 Sin[phi] + g2 Sin[phi]^2 + g3 Sin[phi]^3];
h1 = Coefficient[poly, Sin[phi]];
h2 = Coefficient[poly, Cos[2 phi]];
h3 = Coefficient[poly, Sin[3 phi]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.synchronized-sweep.v1",
  "values" -> <|
    "h1" -> N[h1, 16],
    "h2" -> N[h2, 16],
    "h3" -> N[h3, 16],
    "g1" -> N[g1, 16],
    "g2" -> N[g2, 16],
    "g3" -> N[g3, 16]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
