(* math-qa case math-qa.ad-adamw-beta-edge.v1.
   Exact closed-form reference for AdamW boundary hyperparameters:
   1. beta1 = 1, beta2 = 0.999 (bias_corr1 = 0 -> m_hat = 0, pure weight decay)
   2. beta1 = 0.9, beta2 = 1 (bias_corr2 = 0 -> v_hat = 0, unscaled step -lr*g/eps)
   3. beta1 = 1, beta2 = 1 (bias_corr1 = 0, bias_corr2 = 0 -> pure weight decay)
   4. eps = 0, g = 0 (0 / 0 guarded to 0 -> pure weight decay) *)

Off[General::munfl];

p0 = 2;
g0 = 3/2;
lr = 1/10;
wd = 1/100;
eps = 1*^-4;

adamwStep[p_, g_, l_, b1_, b2_, e_, w_] := Module[
  {m1, v1, bc1, bc2, mh, vh, denom, dir},
  m1 = (1 - b1) * g;
  v1 = (1 - b2) * g^2;
  bc1 = 1 - b1;
  bc2 = 1 - b2;
  mh = If[bc1 > 0, m1 / bc1, m1];
  vh = If[bc2 > 0, v1 / bc2, v1];
  denom = Sqrt[vh] + e;
  dir = If[denom > 0, mh / denom, 0];
  N[p * (1 - l * w) - l * dir, 16]
];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-adamw-beta-edge.v1",
  "p0" -> N[p0, 16],
  "g0" -> N[g0, 16],
  "lr" -> N[lr, 16],
  "wd" -> N[wd, 16],
  "eps" -> N[eps, 16],
  "beta1_one" -> adamwStep[p0, g0, lr, 1, 999/1000, eps, wd],
  "beta2_one" -> adamwStep[p0, g0, lr, 9/10, 1, eps, wd],
  "both_one" -> adamwStep[p0, g0, lr, 1, 1, eps, wd],
  "eps_zero_grad_zero" -> adamwStep[p0, 0, lr, 9/10, 999/1000, 0, wd]
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
