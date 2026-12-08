#!/usr/bin/env wolframscript
(* Vacuum (Kerr at O(a)) check of the projected axial equations against Pani, Berti & Gualtieri 2013 (arXiv 1307.7315),
   App. A1: from their (A1) with L = 1 (Q = 0),
     h0' = [2 F Lam r w h0 + i Lam r (F (Lam - 2) - r^2 w^2) Psi]/(F Lam r^2 w)
           - (i m at M^2/(F Lam^2 M r^4 w^2)) [12 i F Lam M w h0 + (F - 1) Lam^2 r (F (Lam - 2) + r^2 w^2) Psi'],
   Psi = F h1/r, F = 1 - 2M/r, Lam = l(l+1) = 6, at = a/M, eps W = 2 a M/r^3.  Here M = 1.  ASCII only. *)
dir = DirectoryName[$InputFileName];
res = Get[FileNameJoin[{dir, "ht_axial_equations.m"}]];
vac = {m -> Function[x, 1], psi -> Function[x, 0], W -> Function[x, 2 aa/x^3]};
{EtA, ErA, EAB} = Simplify[(res /. vac) /. eps -> 1];   (* eps W -> 2 a/r^3 carries the O(a) *)
tr[e_] := Normal[Series[e, {aa, 0, 1}]];
F = 1 - 2/r; Lam = 6; mm = 2;
Gours = tr[h0'[r] /. Solve[ErA == 0, h0'[r]][[1]]];
PsiSub = {h1[r] -> r P[r]/F, h1'[r] -> D[r P[r]/F, r]};
Gpani = (2 F Lam r w h0[r] + I Lam r (F (Lam - 2) - r^2 w^2) P[r])/(F Lam r^2 w)
        - (I mm aa/(F Lam^2 r^4 w^2)) (12 I F Lam w h0[r] + (F - 1) Lam^2 r (F (Lam - 2) + r^2 w^2) P'[r]);
Print["(rA) at O(a^0) and O(a^1): ours - Pani  = ",
      Simplify[Coefficient[tr[(Gours /. PsiSub) - Gpani], aa, 0]], "  |  ",
      Simplify[Coefficient[tr[(Gours /. PsiSub) - Gpani], aa, 1]]];
Print["our (rA) O(a) part, solved for h0': ", Simplify[Coefficient[Gours /. PsiSub, aa, 1]]];
Print["raw (rA) O(a) part: ", Simplify[Coefficient[tr[ErA], aa, 1]]];
Print["raw (AB) O(a) part: ", Simplify[Coefficient[tr[EAB], aa, 1]]];
Print["raw (tA) O(a) part: ", Simplify[Coefficient[tr[EtA], aa, 1]]];
