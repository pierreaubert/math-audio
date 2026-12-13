(* math-qa case math-qa.halfband-response.v1.
   Polyphase allpass half-band decimation filter
   H(z) = (1/2) (Ae(z^2) + z^-1 Ao(z^2)) with the COEFF_EVEN /
   COEFF_ODD first-order allpass chains of math-analog oversample.rs.
   Ae/Ao are allpass (|A| = 1), so |H| is set purely by their phase
   difference. This oracle evaluates that closed form directly; the
   Rust side measures the downsampler's steady-state sine gain. *)

Off[General::munfl];
coeffEven = {0.04189399199765617, 0.168903482439952, 0.39056077292116603, 0.7438957482684793};
coeffOdd = {0.09972225582869809, 0.2665371166104264, 0.5457820280917869, 0.9036459498964813};

allpassChain[coeffs_, omega_] := Product[(a + Exp[-I omega])/(1 + a Exp[-I omega]), {a, coeffs}];
magAt[f_] := Module[{w = 2 Pi f},
  Abs[0.5 (allpassChain[coeffEven, 2 w] + Exp[-I w] allpassChain[coeffOdd, 2 w])]
];

freqs = {0.05, 0.10, 0.15, 0.20, 0.30, 0.35, 0.40, 0.45};
payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.halfband-response.v1",
  "freqs_cycles_per_up_sample" -> freqs,
  "magnitude" -> (N[magAt[#], 16] & /@ freqs),
  "magnitude_at_quarter_rate" -> N[magAt[0.25], 16]
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
