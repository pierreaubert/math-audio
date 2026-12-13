(* math-qa case math-qa.rir-ssir-edge-cases.v1.
   Reference values for SSIR edge cases and Abel & Huang (2006) echo density:
   1. Exact Gaussian tail probability Erfc[1/Sqrt[2]] and normalized echo density.
   2. Exact B-format pseudo-intensity unit DOA at tiny amplitude (1e-8).
   3. Exact pre-delay segment coverage and LER window-boundary peak rules. *)

gaussianTailProb = N[Erfc[1/Sqrt[2]], 16];
testVec = {1.0, 2.0, 0.5, -1.5, 0.2, -0.8, 1.2, -0.3};
rmsVal = Sqrt[Mean[testVec^2]];
aboveFrac = Count[Abs[testVec], x_ /; x > rmsVal] / Length[testVec];
normEchoDensity = N[aboveFrac / gaussianTailProb, 16];

bformatVec = {1.0, 2.0, -1.0};
bformatUnit = N[bformatVec / Norm[bformatVec], 16];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.rir-ssir-edge-cases.v1",
  "gaussian_tail_prob" -> gaussianTailProb,
  "test_echo_density" -> normEchoDensity,
  "bformat_unit_doa" -> bformatUnit,
  "bformat_tiny_scale" -> 1.0*^-8,
  "mixing_tiny_scale" -> 1.0*^-13
|>;

WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
