(* math-qa case math-qa.opt-continuous-area-cvar.v1.
   Exact symbolic integrals for 2-D and 3-D Gauss-Legendre polynomial exactness,
   custom density importance weighting, analytical Uniform CVaR_alpha, and
   symmetric truncated-Gaussian variance. *)

Off[General::munfl];

gl2d = Integrate[
    x^4 y^2 + 3 x^2 y - 2 x + 5 y^4 + 1, {x, 0, 2}, {y, -1, 3}
  ] / ((2 - 0) (3 - (-1)));

gl3d = Integrate[
    x^4 + 2 y^3 z^2 - 4 x^2 z + 7, {x, -1, 1}, {y, 0, 1}, {z, 1, 3}
  ] / ((1 - (-1)) (1 - 0) (3 - 1));

glCustom = Integrate[x^2 * (3 x^2), {x, 0, 1}] / Integrate[3 x^2, {x, 0, 1}];

cvarAlphas = {1/4, 1/2, 1};
cvarUniform = Table[
  (1/a) Integrate[u, {u, 1 - a, 1}],
  {a, cvarAlphas}
];

mu = 3/2;
varIn = 1/4;
k = 2;
phiK = PDF[NormalDistribution[0, 1], k];
truncGaussVar = varIn * (1 - 2 k phiK / Erf[k / Sqrt[2]]);

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-continuous-area-cvar.v1",
  "gl_2d_exact" -> N[gl2d, 16],
  "gl_2d_tolerance" -> 1.*^-12,
  "gl_3d_exact" -> N[gl3d, 16],
  "gl_3d_tolerance" -> 1.*^-12,
  "gl_custom_exact" -> N[glCustom, 16],
  "gl_custom_tolerance" -> 1.*^-12,
  "cvar_alphas" -> N[cvarAlphas, 16],
  "cvar_uniform_exact" -> N[cvarUniform, 16],
  "cvar_uniform_tolerance" -> 2.*^-3,
  "trunc_gaussian_mean" -> N[mu, 16],
  "trunc_gaussian_var_input" -> N[varIn, 16],
  "trunc_gaussian_k" -> N[k, 16],
  "trunc_gaussian_exact_var" -> N[truncGaussVar, 16],
  "trunc_gaussian_tolerance" -> 5.*^-3
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
