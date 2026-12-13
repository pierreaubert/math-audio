(* math-qa case math-qa.opt-lshade-sizing.v1.
   Tanabe & Fukunaga (2014) L-SHADE linear population size reduction (LPSR)
   and external archive sizing:
     NP_init(n) = Max[npInit * n, 10]
     NP(nfev, maxNfev) = If[npFinal >= NP_init, NP_init,
       If[maxNfev == 0, If[nfev == 0, NP_init, npFinal],
         Clip[Round[npFinal + (NP_init - npFinal) * (1 - Min[nfev/maxNfev, 1])], {npFinal, NP_init}]
       ]
     ]
     archiveSize(np, arcRate) = If[arcRate <= 0 || np == 0, 0, Ceiling[arcRate * np]]
     pbestSize(np, p) = If[np == 0, 0, Clip[Ceiling[p * np], {1, np}]]
*)

lshadeInit[npInit_, nDim_] := Max[npInit * nDim, 10];

lshadePop[npInit_, npFinal_, nDim_, nfev_, maxNfev_] := Module[
  {n0 = lshadeInit[npInit, nDim], progress},
  If[npFinal >= n0, Return[n0]];
  If[maxNfev == 0, Return[If[nfev == 0, n0, npFinal]]];
  progress = Min[N[nfev / maxNfev, 30], 1];
  Clip[Round[npFinal + (n0 - npFinal) * (1 - progress)], {npFinal, n0}]
];

archiveCap[np_, arcRate_] := If[arcRate <= 0 || np == 0, 0, Ceiling[N[arcRate * np, 30]]];

pbestCap[np_, p_] := If[np == 0, 0, Clip[Ceiling[N[p * np, 30]], {1, np}]];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-lshade-sizing.v1",
  "standard_trajectory" -> <|
    "np_init" -> lshadeInit[18, 10],
    "np_0" -> lshadePop[18, 4, 10, 0, 10000],
    "np_quarter" -> lshadePop[18, 4, 10, 2500, 10000],
    "np_half" -> lshadePop[18, 4, 10, 5000, 10000],
    "np_end" -> lshadePop[18, 4, 10, 10000, 10000],
    "np_over" -> lshadePop[18, 4, 10, 15000, 10000]
  |>,
  "boundary_np_final_gt_init" -> <|
    "np_init" -> lshadeInit[1, 1],
    "np_0" -> lshadePop[1, 20, 1, 0, 1000],
    "np_half" -> lshadePop[1, 20, 1, 500, 1000],
    "np_end" -> lshadePop[1, 20, 1, 1000, 1000]
  |>,
  "boundary_zero_budget" -> <|
    "np_0_0" -> lshadePop[18, 4, 10, 0, 0],
    "np_nonzero_0" -> lshadePop[18, 4, 10, 5, 0]
  |>,
  "archive_sizes" -> <|
    "standard_100" -> archiveCap[100, 21/10],
    "zero_rate" -> archiveCap[100, 0],
    "zero_np" -> archiveCap[0, 21/10]
  |>,
  "pbest_sizes" -> <|
    "p0_np10" -> pbestCap[10, 0],
    "p1_np10" -> pbestCap[10, 1],
    "p_std_np100" -> pbestCap[100, 11/100],
    "np0" -> pbestCap[0, 11/100]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
