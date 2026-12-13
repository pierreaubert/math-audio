(* math-qa case math-qa.opt-lshade-pbest-archive.v1.
   Exact theoretical L-SHADE current-to-pbest/1 expectations (Tanabe & Fukunaga 2014):
   1) Archive union sampling probability for r2 in (P \ {i, r1}) U A:
      P(archive | NP, |A|) = |A| / ((NP - 2) + |A|).
      For NP = 20, |A| = 1: 1/19.
      For NP = 6,  |A| = 10: 10/14 = 5/7.
   2) pbest expected value when p = 1.0 (pbest_size = NP) on sorted 1D population {0, ..., NP-1}:
      E[x_pbest] = (NP - 1)/2 = 4.5 for NP = 10.
      By symmetry E[x_r1 - x_r2] = 0, so E[trial] = E[x_i] + E[F]*(E[x_pbest] - E[x_i]) = 4.5. *)

Off[General::munfl];

pArch[np_, arch_] := N[arch / ((np - 2) + arch), 16];
pBestMean[np_] := N[Mean[Range[0, np - 1]], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-lshade-pbest-archive.v1",
  "p_arch_20_1" -> pArch[20, 1],
  "p_arch_6_10" -> pArch[6, 10],
  "pbest_mean_np10" -> pBestMean[10]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
