#!/usr/bin/env wolframscript
(* Is our vacuum O(a) master equation equivalent to Pani's once P'' in the O(a) terms is replaced by the O(a^0) equation? *)
F = 1 - 2/r; Fp = D[F, r]; V = F (6/r^2 - 6/r^3);
ours = (4 (r - 2)^2/(r^5 w)) P2 - (8 (14 - 13 r + 3 r^2)/(r^6 w)) P1 + ((80 - 40 r - 4 r^4 w^2)/(r^7 w)) P0;
P2rule = P2 -> (-F Fp P1 - (w^2 - V) P0)/F^2;
pani = -2 ((4 w/r^3 - (r - 2) (12 r - 32)/(r^7 w)) P0 + 12 F^2/(r^4 w) P1);
Print["ours (P'' eliminated) - Pani  = ", Simplify[(ours /. P2rule) - pani]];
