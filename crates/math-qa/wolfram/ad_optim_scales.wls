(* math-qa case math-qa.ad-optim-scales.v1.
   Exact closed-form reference for math-autodiff::optim scale & boundary fixes:
   1. AdamW clipped step with huge f32 gradient (1e20) and max_grad_norm = 1.0.
   2. L-BFGS exact minimizer on small-scale quadratic f(x) = 0.5*1e-12*((x0-3)^2 + 4*(x1+2)^2)
      and history_size = 0 steepest-descent target {1, 2}.
   3. GaussNewtonLm exact minimizer on small-scale linear residual r(x) = 1e-10*{2*x0+x1-5, x0-3*x1+1}. *)

Off[General::munfl];

(* 1. AdamW single clipped step (exact rational arithmetic rounded to 16 digits) *)
p0 = 2;
gRaw = 1*^20;
maxNorm = 1;
lr = 1/10;
beta1 = 9/10;
beta2 = 999/1000;
eps = 1*^-8;
wd = 1/100;

gClipped = gRaw * Min[1, maxNorm / Abs[gRaw]];
m1 = (1 - beta1) * gClipped;
v1 = (1 - beta2) * gClipped^2;
mHat = m1 / (1 - beta1);
vHat = v1 / (1 - beta2);
p1 = N[p0 * (1 - lr * wd) - lr * mHat / (Sqrt[vHat] + eps), 16];

(* 2. L-BFGS small-scale quadratic minimizer *)
lbfgsObj[x0_, x1_] := (1*^-12 / 2) * ((x0 - 3)^2 + 4 * (x1 + 2)^2);
lbfgsSol = Minimize[lbfgsObj[x0, x1], {x0, x1}];
lbfgsMinLoss = N[lbfgsSol[[1]], 16];
lbfgsMinParams = N[{x0, x1} /. lbfgsSol[[2]], 16];

(* 3. Gauss-Newton LM small-scale linear least-squares exact solution *)
gnEqs = {1*^-10 * (2 * x0 + x1 - 5) == 0, 1*^-10 * (x0 - 3 * x1 + 1) == 0};
gnSol = Solve[gnEqs, {x0, x1}][[1]];
gnMinParams = N[{x0, x1} /. gnSol, 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.ad-optim-scales.v1",
  "adamw_clipped" -> <|
    "p1" -> p1
  |>,
  "lbfgs_small_scale" -> <|
    "params" -> lbfgsMinParams,
    "loss" -> lbfgsMinLoss
  |>,
  "gn_small_scale" -> <|
    "params" -> gnMinParams
  |>
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
