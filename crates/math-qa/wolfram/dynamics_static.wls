(* math-qa case math-qa.dynamics-static.v1.
   Static curves of the compressor and downward expander
   (Giannoulis, Massberg & Reiss, JAES 2012): above threshold the
   compressor output is T + (in - T)/R, below threshold the expander
   output is T + R (in - T). Gain reduction / attenuation is the
   input-minus-output difference, with the quadratic soft-knee
   interpolation and the expander range cap. *)

Off[General::munfl];
thresh = -20.;
rangeCap = 40.;

compressGr[in_, r_, knee_] := Module[{slope = 1. - 1./r},
  Which[
    knee < 0.1, If[in <= thresh, 0., (in - thresh) slope],
    in < thresh - knee/2., 0.,
    in > thresh + knee/2., (in - thresh) slope,
    True, ((in - thresh + knee/2.)/knee)^2 (knee/2.) slope
  ]
];
expandAtten[in_, r_, knee_] := Module[{slope = r - 1.},
  Min[rangeCap, Which[
    knee < 0.1, If[in >= thresh, 0., (thresh - in) slope],
    in > thresh + knee/2., 0.,
    in < thresh - knee/2., (thresh - in) slope,
    True, ((thresh + knee/2. - in)/knee)^2 (knee/2.) slope
  ]]
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.dynamics-static.v1",
  "threshold_db" -> thresh,
  "range_cap_db" -> rangeCap,
  "values" -> <|
    "comp_r4_m8" -> N[compressGr[-8., 4., 0.], 16],
    "comp_r4_knee_m20" -> N[compressGr[-20., 4., 6.], 16],
    "exp_r2_m30" -> N[expandAtten[-30., 2., 0.], 16],
    "exp_r4_m30" -> N[expandAtten[-30., 4., 0.], 16],
    "exp_r4_m32" -> N[expandAtten[-32., 4., 0.], 16],
    "exp_r4_knee_m20" -> N[expandAtten[-20., 4., 6.], 16],
    "exp_r4_m80_capped" -> N[expandAtten[-80., 4., 0.], 16]
  |>
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
