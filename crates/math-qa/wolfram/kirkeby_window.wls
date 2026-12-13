(* math-qa case math-qa.kirkeby-window.v1.
   FirDesignConfig.window selects the final Kirkeby windowing, so
   two designs differing only in that field must have tap ratios
   equal to the window ratios. Closed-form Hann and Blackman
   windows (Harris 1978) at n = 2048 for the recorded indices. *)

Off[General::munfl];
n = 2048;
indices = {256, 512, 768, 1280, 1536, 1792};
hann[i_] := 0.5 (1. - Cos[2. Pi i/(n - 1.)]);
blackman[i_] := 0.42 - 0.5 Cos[2. Pi i/(n - 1.)] + 0.08 Cos[4. Pi i/(n - 1.)];
(* Kaiser with beta = 5, the fir_phase.rs convention. With beta = 0
   this collapses to BesselI[0,0]/BesselI[0,0] = 1 (rectangular). *)
kaiserBeta = 5.;
kaiser[i_] := BesselI[0, kaiserBeta Sqrt[1. - ((2. i - (n - 1.))/(n - 1.))^2]]/BesselI[0, kaiserBeta];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.kirkeby-window.v1",
  "n_taps" -> n,
  "indices" -> indices,
  "hann" -> (N[hann[#], 16] & /@ indices),
  "blackman" -> (N[blackman[#], 16] & /@ indices),
  "kaiser_beta" -> kaiserBeta,
  "kaiser" -> (N[kaiser[#], 16] & /@ indices)
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
