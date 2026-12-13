(* Oracle: Exact H1 transfer response H1[k] = Sum[Y_i[k] Conjugate[X_i[k]]] / Sum[|X_i[k]|^2]
   across normal (1.0), small (1e-4), tiny (1e-7), huge (1e20), and zero-input regimes. *)

h1Bin[xs_, ys_] := Module[{num, den},
  num = Total[MapThread[(#2[[1]] + I #2[[2]]) * Conjugate[#1[[1]] + I #1[[2]]] &, {xs, ys}]];
  den = Total[Map[(#[[1]]^2 + #[[2]]^2) &, xs]];
  If[den > 0, {Re[num/den], Im[num/den]}, {0.0, 0.0}]
];

makeCase[id_, scale_, gainRe_, gainIm_] := Module[{xs, ys, expected},
  xs = {
    {{1.0 * scale, 0.5 * scale}, {0.0, 0.0}},
    {{0.5 * scale, -1.0 * scale}, {0.0, 0.0}},
    {{-0.75 * scale, 0.25 * scale}, {0.0, 0.0}},
    {{0.25 * scale, 0.75 * scale}, {0.0, 0.0}}
  };
  ys = Map[
    Function[spec,
      Map[
        Function[c,
          With[{z = (c[[1]] + I c[[2]]) * (gainRe + I gainIm)},
            {N[Re[z], 16], N[Im[z], 16]}
          ]
        ],
        spec
      ]
    ],
    xs
  ];
  xs = Map[Function[spec, Map[{N[#[[1]], 16], N[#[[2]], 16]} &, spec]], xs];
  expected = Table[
    With[{res = h1Bin[xs[[All, b]], ys[[All, b]]]},
      {N[res[[1]], 16], N[res[[2]], 16]}
    ],
    {b, 1, 2}
  ];
  <|"id" -> id, "inputs" -> xs, "outputs" -> ys, "expected" -> expected|>
];

cases = {
  makeCase["unity", 1.0, 2.0, -0.5],
  makeCase["small_1e_4", 10^-4, 2.0, 0.25],
  makeCase["tiny_1e_7", 10^-7, -1.5, 0.75],
  makeCase["huge_1e20", 10^20, 0.5, -1.25]
};

out = <|"case" -> "math-qa.dsp-h1-scale.v1", "cases" -> cases|>;
Print[ExportString[out, "RawJSON", "Compact" -> True]];
