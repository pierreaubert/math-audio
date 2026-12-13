(* math-qa case math-qa.autodiff-bandpass.v1.
   RBJ bandpass (constant 0 dB peak gain) specified by its -3 dB
   edge frequencies f1, f2: the centre is the geometric mean
   f0 = Sqrt[f1 f2], the bandwidth in octaves is Log2[f2/f1], and
   alpha = Sin[w0] Sinh[(Log[2]/2) BW w0 / Sin[w0]]. *)

Off[General::munfl];
sr = 48000.;
f1 = 300.;
f2 = 3000.;
nfft = 16384;
f0 = N[Sqrt[f1 f2], 16];
bw = N[Log2[f2/f1], 16];
w0 = N[2 Pi f0/sr, 16];
alpha = Sin[w0] Sinh[(Log[2.]/2.) bw w0/Sin[w0]];
b0 = alpha;
b2 = -alpha;
a0 = 1. + alpha;
a1 = -2. Cos[w0];
a2 = 1. - alpha;

response[f_] := Module[{z = Exp[-I 2 Pi f/sr]},
  (b0 + b2 z^2)/(a0 + a1 z + a2 z^2)
];
bins = {102, 324, 1024};
binFreqs = bins sr/nfft;
payload = <|
  "schema_version" -> 1,
  "case" -> "math-qa.autodiff-bandpass.v1",
  "nfft" -> nfft,
  "bins" -> bins,
  "bin_freqs_hz" -> binFreqs,
  "response_re_im" -> ({N[Re[#], 16], N[Im[#], 16]} & /@ (response[#] & /@ binFreqs))
|>;
WriteString[$Output, ExportString[payload, "RawJSON", "Compact" -> True], "\n"];
