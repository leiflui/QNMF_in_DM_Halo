(* Static spherical anisotropic background; axial perturbations with the fluid's axial velocity free (Eulerian
   anisotropy frame, k_mu ∝ d_mu r).  ASCII only.
   Background ds^2 = -A dt^2 + B dr^2 + r^2 dOmega^2;  8 pi T^mu_nu = G^mu_nu = diag(-rho, pr, pt, pt).
   Fluid: T_{mu nu} = (rho + pt) u u + pt g + (pr - pt) k k.  Axial: delta u_phi = U(r) S, delta k = 0, delta rho = delta p = 0.
   Checks: (1) only (t phi) contains U;  (2) (r phi) + (th phi) reduce to Cardoso et al. 2022's master equation
   V = A [l(l+1)/r^2 - 6 m/r^3 + m'/r^2]  when pr = 0. *)
X = {t, r, th, ph};
g0 = DiagonalMatrix[{-A[r], B[r], r^2, r^2 Sin[th]^2}];
christ[g_] := Module[{gi = Inverse[g]}, Table[Sum[gi[[a, d]] (D[g[[d, b]], X[[c]]] + D[g[[d, c]], X[[b]]] - D[g[[b, c]], X[[d]]]), {d, 4}]/2, {a, 4}, {b, 4}, {c, 4}]];
ricci[g_] := Module[{G = christ[g]}, Table[Sum[D[G[[a, b, c]], X[[a]]] - D[G[[a, b, a]], X[[c]]] + Sum[G[[a, a, d]] G[[d, b, c]] - G[[a, c, d]] G[[d, b, a]], {d, 4}], {a, 4}], {b, 4}, {c, 4}]];
einstein[g_] := Module[{R = ricci[g], gi = Inverse[g]}, R - g Tr[gi . R]/2];
G0 = Simplify[einstein[g0]];
Gmix = Simplify[Inverse[g0] . G0];
rho = -Gmix[[1, 1]]; pr = Gmix[[2, 2]]; pt = Gmix[[3, 3]];
Print["pt == phph: ", Simplify[Gmix[[3, 3]] - Gmix[[4, 4]]] === 0];
Do[
  Y = LegendreP[L, Cos[th]]; S = Sin[th] D[Y, th]; E1 = Exp[-I w t];
  h = ConstantArray[0, {4, 4}];
  h[[1, 4]] = h[[4, 1]] = h0[r] E1 S; h[[2, 4]] = h[[4, 2]] = h1[r] E1 S;
  dG = D[einstein[g0 + eps h], eps] /. eps -> 0;
  u = {-Sqrt[A[r]], 0, 0, 0}; du = {0, 0, 0, U[r] E1 S};
  dT = Table[(rho + pt) (du[[m]] u[[n]] + u[[m]] du[[n]]) + pt h[[m, n]], {m, 4}, {n, 4}];
  eq[{m_, n_}] := Simplify[(dG[[m, n]] - dT[[m, n]])/(E1 S)];
  eTP = eq[{1, 4}]; eRP = eq[{2, 4}]; eHP = eq[{3, 4}];
  Print["l = ", L, ": U appears in (t phi): ", ! FreeQ[eTP, U], ", (r phi): ", ! FreeQ[eRP, U], ", (th phi): ", ! FreeQ[eHP, U],
        "; theta left: ", ! FreeQ[{eTP, eRP, eHP}, th]];
  (* master equation check *)
  h0s = Solve[eHP == 0, h0'[r]];
  Print["  (th phi) = ", Simplify[eHP]];
  sub = {A -> Function[rr, (1 - 2 m[rr]/rr) Exp[2 psi[rr]]], B -> Function[rr, 1/(1 - 2 m[rr]/rr)]};
  dpsi = {psi'[r] -> m'[r]/(r - 2 m[r]), psi''[r] -> D[m'[r]/(r - 2 m[r]), r]};
  F = Sqrt[A[r]/B[r]];
  (* standard reduction: from (th phi), -I w h0 = (stuff) d/dr(...h1); eliminate h0 from (r phi) using (th phi) *)
  h0expr = Solve[eHP == 0, h0[r]];
  If[h0expr === {}, Print["  (th phi) not algebraic in h0"]; Continue[]];
  red = Simplify[(eRP /. h0expr[[1]]) /. {h0'[r] -> D[h0[r] /. h0expr[[1]], r]}];
  red = Simplify[red /. h1 -> Function[rr, rr Psi[rr]/Sqrt[A[rr]/B[rr]]]];
  master = F D[F D[Psi[r], r], r] + (w^2 - A[r] (L (L + 1)/r^2 - 6 m[r]/r^3 + m'[r]/r^2)) Psi[r];
  redS = Simplify[(red /. sub) /. dpsi]; masS = Simplify[(master /. sub) /. dpsi];
  ratio = Simplify[Coefficient[Expand[redS], Psi''[r]]/Coefficient[Expand[masS], Psi''[r]]];
  Print["  (r phi) - ratio * master (pr = 0 background) = ", Simplify[redS - ratio masS]];
  , {L, 2, 3}];
