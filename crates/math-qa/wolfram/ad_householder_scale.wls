(* math-qa case math-qa.ad-householder-scale.v1.
   Exact Householder reflection H(v) = I - 2 v v^T / ||v||^2 and its reverse-mode
   VJP grad_v = D_v (Tr[G^T H(v)]) across extreme vector scales where naive
   ||v||^2 and ||v||^4 overflow or underflow in f32 and f64. *)

Off[General::munfl];

householderMat[v_List] := Module[{n = Length[v], n2},
  n2 = Total[v^2];
  IdentityMatrix[n] - (2/n2) Outer[Times, v, v]
];

householderVjp[v_List, g_List] := Module[{n2, symMv, quad},
  n2 = Total[v^2];
  symMv = (g + Transpose[g]).v;
  quad = v.g.v;
  -(2/n2) symMv + (4/(n2^2)) quad v
];

vBase = {1, -2, 1/2};
gMat = {{1, 1/2, -3/10}, {1/5, -7/10, 2/5}, {-1/2, 9/10, 1/10}};

hExact = N[householderMat[vBase], 20];
gvUnit = N[householderVjp[vBase, gMat], 20];
gvScale1e10 = N[householderVjp[vBase * 10^10, gMat], 20];
gvScale1eMinus12 = N[householderVjp[vBase * 10^-12, gMat], 20];
gvScale1e80 = N[householderVjp[vBase * 10^80, gMat], 20];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-householder-scale.v1",
  "v_base" -> N[vBase, 16],
  "g_flat" -> Flatten[N[gMat, 16]],
  "h_exact_flat" -> Flatten[hExact],
  "gv_unit" -> gvUnit,
  "gv_1e10" -> gvScale1e10,
  "gv_1e_minus12" -> gvScale1eMinus12,
  "gv_1e80" -> gvScale1e80
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
