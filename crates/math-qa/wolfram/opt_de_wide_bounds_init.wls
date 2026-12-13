(* math-qa case math-qa.opt-de-wide-bounds-init.v1.
   Exact convex interpolation (1 - u)*lo + u*hi for wide finite bounds
   lo = -10^308, hi = 10^308 where naive (hi - lo) overflows IEEE 754 f64.
   Also checks f(x) = (x / 10^308)^2 at sample points. *)

Off[General::munfl];

lo = -10^308;
hi = 10^308;
uVals = {0, 1/4, 1/2, 3/4, 1};
pts = Table[N[(1 - u) * lo + u * hi, 16], {u, uVals}];
objVals = Table[N[(x / 10^308)^2, 16], {x, pts}];

payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.opt-de-wide-bounds-init.v1",
  "lo" -> N[lo, 16],
  "hi" -> N[hi, 16],
  "interp_pts" -> pts,
  "obj_vals" -> objVals
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
