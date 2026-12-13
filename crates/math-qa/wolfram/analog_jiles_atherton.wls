(* math-qa case math-qa.analog-jiles-atherton.v1.
   Independent Wolfram oracle for HysteresisState::JilesAtherton in
   crates/math-analog/src/effects.rs.
   Evaluates the normalized Jiles-Atherton 4-substep midpoint ODE with
   physical pinning gate and non-negative pinning denominator across both
   the moderate-coercivity regime (a=0.2, g=0.8) and the TapeModel steep
   reversal regime (a=0.12, g=1.0). *)

Off[General::munfl];

langevin[x_] := If[Abs[x] < 10^-6, x/3 - x^3/45, Coth[x] - 1/x];
langevinDeriv[x_] := If[Abs[x] < 10^-4, 1/3 - x^2/15 + 2 x^4/189, 1/x^2 - Csch[x]^2];

jaProcess[inputs_, coercivity_, loopGain_] := Module[
  {state = SetPrecision[0, 30], prevH = SetPrecision[0, 30], alpha, pinning, revFrac,
   out = {}, dh, subDh, dir, hSub, he, q, man, dman, diff, effDenom, irrev, denomTot, dmdh},
  alpha = SetPrecision[loopGain, 30] / 5;
  pinning = SetPrecision[coercivity, 30] * (1 + SetPrecision[loopGain, 30]);
  revFrac = SetPrecision[loopGain, 30] / 2;
  Do[
    With[{h = SetPrecision[hRaw, 30]},
      dh = h - prevH;
      subDh = dh / 4;
      dir = If[dh >= 0, 1, -1];
      Do[
        hSub = prevH + (step + 1/2) * subDh;
        he = hSub + alpha * state;
        q = he / SetPrecision[coercivity, 30];
        man = langevin[q];
        dman = langevinDeriv[q] / SetPrecision[coercivity, 30];
        diff = man - state;
        effDenom = dir * Max[pinning - alpha * diff * dir, Max[pinning / 10, 10^-5]];
        irrev = If[diff * dir > 0, diff / effDenom, 0];
        denomTot = Max[1 - alpha * revFrac * dman, 1/10];
        dmdh = ((1 - revFrac) * irrev + revFrac * dman) / denomTot;
        state = Clip[state + subDh * dmdh, {-1, 1}];
        , {step, 0, 3}
      ];
      prevH = h;
      AppendTo[out, N[h + SetPrecision[loopGain, 30] * (state - h), 16]];
    ],
    {hRaw, inputs}
  ];
  out
];

normalIn = {0.0, 0.2, 0.5, 0.8, 0.5, 0.0, -0.5, -0.8, -0.3, 0.4, 0.8};
reversalIn = {0.0, -0.9, 1.0, -0.9, 0.0};
steepIn = {0.0, -0.8, 0.8, -0.8, 0.0};

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.analog-jiles-atherton.v1",
  "normal" -> <|
    "coercivity" -> 0.2,
    "loop_gain" -> 0.8,
    "inputs" -> normalIn,
    "outputs" -> jaProcess[normalIn, 2/10, 8/10]
  |>,
  "reversal" -> <|
    "coercivity" -> 0.12,
    "loop_gain" -> 1.0,
    "inputs" -> reversalIn,
    "outputs" -> jaProcess[reversalIn, 12/100, 1]
  |>,
  "steep_reversal" -> <|
    "coercivity" -> 0.08,
    "loop_gain" -> 1.0,
    "inputs" -> steepIn,
    "outputs" -> jaProcess[steepIn, 8/100, 1]
  |>
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
