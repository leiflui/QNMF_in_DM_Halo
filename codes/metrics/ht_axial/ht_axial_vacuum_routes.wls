#!/usr/bin/env wolframscript
(* Vacuum (Kerr, O(a)): reduce to the Psi master equation by two routes and compare with Pani et al. 2013:
     route T: (rA) + (tA)   [Pani's route; in vacuum (tA) has no fluid velocity]
     route B: (rA) + (AB)   [route used in ht_axial_reduce.wls]
   Pani (Q = 0, l = 2, m = 2, M = 1):  F^2 P'' + F F' P' + (w^2 - V_RW) P - 2 a [V1 P + V2 P'] = 0,
     V1 = 4 w/r^3 - (r - 2)(12 r - 32)/(r^7 w),  V2 = 12 F^2/(r^4 w).   ASCII only. *)
dir = DirectoryName[$InputFileName];
res = Get[FileNameJoin[{dir, "ht_axial_equations.m"}]];
vac = {m -> Function[x, 1], psi -> Function[x, 0], W -> Function[x, 2 aa/x^3], U -> Function[x, 0]};
{EtA, ErA, EAB} = Simplify[(res /. vac) /. eps -> 1];
tr[e_] := Normal[Series[e, {aa, 0, 1}]];
F = 1 - 2/r;
G = tr[h0'[r] /. Solve[ErA == 0, h0'[r]][[1]]];
master[E2_] := Module[{E2b, H, ode, sub, ode2, cn},
  E2b = tr[E2 /. h0''[r] -> D[G, r] /. h0'[r] -> G];
  H = tr[h0[r] /. Solve[E2b == 0, h0[r]][[1]]];
  ode = tr[D[H, r] - (G /. h0[r] -> H)];
  sub = {h1[r] -> r P[r]/F, h1'[r] -> D[r P[r]/F, r], h1''[r] -> D[r P[r]/F, {r, 2}]};
  ode2 = tr[ode /. sub];
  cn = Coefficient[Coefficient[ode2, aa, 0], P''[r]];
  tr[ode2 F^2/cn]];
pani = F^2 P''[r] + F D[F, r] P'[r] + (w^2 - F (6/r^2 - 6/r^3)) P[r]
       - 2 aa ((4 w/r^3 - (r - 2) (12 r - 32)/(r^7 w)) P[r] + 12 F^2/(r^4 w) P'[r]);
Do[
  mst = master[If[route == "T", EtA, EAB]];
  d = Simplify[tr[mst - pani]];
  Print["route ", route, ": O(a^0) diff = ", Simplify[Coefficient[d, aa, 0]], ";  O(a^1) diff = ",
        Simplify[Coefficient[d, aa, 1]]];
  Print["   our O(a) terms: P'' ", Simplify[Coefficient[Coefficient[mst, aa, 1], P''[r]]], ",  P' ",
        Simplify[Coefficient[Coefficient[mst, aa, 1], P'[r]]], ",  P ", Simplify[Coefficient[Coefficient[mst, aa, 1], P[r]]]],
  {route, {"T", "B"}}];
