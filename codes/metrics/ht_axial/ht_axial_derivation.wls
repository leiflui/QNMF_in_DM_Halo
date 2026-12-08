#!/usr/bin/env wolframscript
(* Axial (l = 2, m = 2) perturbations of the Hartle-Thorne (O(eps)) extension of a static Einstein cluster
   (Cardoso et al. 2022 / Pezzella et al. 2025), with the consistent fluid closure (Eulerian radial frame k, ZAMO fluid,
   p_r = 0).  Semi-analytic benchmark for METRICS: independent of numeric_operator (own gauge, own derivation).

   Signature (-,+,+,+), G = 8 pi T.  Background to O(eps):
     ds^2 = -A dt^2 + B dr^2 + r^2 dth^2 + r^2 sin^2 th (dph - eps W dt)^2   (g_tt's O(eps^2) dropped)
   Perturbation (Regge-Wheeler gauge), Y = sin^2 th e^{2 i ph}, factor e^{-i w t}:
     h_tA = h0(r) S_A, h_rA = h1(r) S_A,  S_th = -(1/sin) d_ph Y,  S_ph = sin d_th Y;
   fluid: u_A = lam U(r) S_A, u_r = 0, u_t from normalisation.
   Output: the (tA), (rA), (AB) equations projected on the l = 2, m = 2 axial harmonics, to O(lam) and O(eps),
   written to ht_axial_equations.m (InputForm).  ASCII only (wolframscript does not read Greek letters). *)

trunc[e_] := Normal[Series[e, {lam, 0, 1}, {eps, 0, 1}]];
X = {t, r, th, ph};
g0 = {{-A[r], 0, 0, -eps W[r] r^2 Sin[th]^2}, {0, B[r], 0, 0}, {0, 0, r^2, 0},
      {-eps W[r] r^2 Sin[th]^2, 0, 0, r^2 Sin[th]^2}};
fac = Exp[2 I ph - I w t];
Sth = -2 I Sin[th] fac;
Sph = 2 Sin[th]^2 Cos[th] fac;
hh = ConstantArray[0, {4, 4}];
hh[[1, 3]] = hh[[3, 1]] = h0[r] Sth; hh[[1, 4]] = hh[[4, 1]] = h0[r] Sph;
hh[[2, 3]] = hh[[3, 2]] = h1[r] Sth; hh[[2, 4]] = hh[[4, 2]] = h1[r] Sph;
g = g0 + lam hh;

Print["inverse metric"];
gi = Map[trunc, Inverse[g], {2}];
Print["Christoffels"];
Gam = Table[trunc[Sum[gi[[a, d]] (D[g[[d, b]], X[[c]]] + D[g[[d, c]], X[[b]]] - D[g[[b, c]], X[[d]]]), {d, 4}]/2],
            {a, 4}, {b, 4}, {c, 4}];
Print["Ricci"];
Ric = Table[trunc[Sum[D[Gam[[a, b, c]], X[[a]]], {a, 4}] - Sum[D[Gam[[a, b, a]], X[[c]]], {a, 4}]
              + Sum[Gam[[a, a, d]] Gam[[d, b, c]] - Gam[[a, c, d]] Gam[[d, b, a]], {a, 4}, {d, 4}]], {b, 4}, {c, 4}];
Rs = trunc[Sum[gi[[a, b]] Ric[[a, b]], {a, 4}, {b, 4}]];
Gt = Map[trunc, Ric - g Rs/2, {2}];

Print["matter"];
u0up = {1/Sqrt[A[r]], 0, 0, eps W[r]/Sqrt[A[r]]};
u0dn = Map[trunc, g0 . u0up];
udn = u0dn + lam {dut, 0, U[r] Sth, U[r] Sph};
nrm = trunc[udn . gi . udn];
sol = Solve[Coefficient[nrm, lam, 1] == 0, dut][[1]];
udn = Map[trunc, udn /. sol];
uup = Map[trunc, gi . udn];
ktil = Map[trunc, {0, 1, 0, 0} - uup[[2]] udn];
Nk = trunc[Sqrt[trunc[ktil . gi . ktil]]];
kdn = Map[trunc, ktil/Nk];
Tdn = Map[trunc, rho[r] Outer[Times, udn, udn] + pt[r] (g + Outer[Times, udn, udn] - Outer[Times, kdn, kdn]), {2}];
EE = Map[trunc, Gt - 8 Pi Tdn, {2}];

Print["background checks"];
(* Einstein cluster: B = 1/(1 - 2m/r), A = e^{2 psi}(1 - 2m/r), psi' = m'/(r - 2m), rho = m'/(4 pi r^2),
   pt = m rho/(2 (r - 2m)) *)
bgrules = {B -> Function[x, 1/(1 - 2 m[x]/x)], A -> Function[x, Exp[2 psi[x]] (1 - 2 m[x]/x)],
           rho -> Function[x, m'[x]/(4 Pi x^2)], pt -> Function[x, m[x] m'[x]/(8 Pi x^2 (x - 2 m[x]))]};
psirule = {psi'[r] -> m'[r]/(r - 2 m[r]), psi''[r] -> D[m'[r]/(r - 2 m[r]), r]};
E00 = Map[Simplify[Coefficient[Coefficient[#, lam, 0], eps, 0] /. bgrules /. psirule] &, EE, {2}];
Print["O(lam^0 eps^0) residual (should be 0): ", Simplify[E00]];
E01 = Simplify[Coefficient[Coefficient[EE[[1, 4]], lam, 0], eps, 1] /. bgrules /. psirule];
Print["O(lam^0 eps^1), (t ph) component: ", E01];

Print["projections"];
(* strip the e^{2 i ph - i w t} factor; conjugate angular parts *)
Sthc = 2 I Sin[th]; Sphc = 2 Sin[th]^2 Cos[th];
strip[e_] := Simplify[e/fac];
proj[a_] := Integrate[Expand[(strip[Coefficient[EE[[a, 3]], lam, 1]] Sthc
              + strip[Coefficient[EE[[a, 4]], lam, 1]] Sphc/Sin[th]^2) Sin[th]], {th, 0, Pi}];
Pt = proj[1]; Pr = proj[2];
(* axial tensor harmonic on the unit sphere: S_AB = (nabla_A S_B + nabla_B S_A)/2 *)
Sang = {-2 I Sin[th], 2 Sin[th]^2 Cos[th]}; (* S_th, S_ph without the e^{...} factor; d_ph -> 2 i *)
dS = {{D[Sang[[1]], th], 2 I Sang[[1]]}, {D[Sang[[2]], th], 2 I Sang[[2]]}}; (* d_A S_B, A = th, ph *)
GamS = {{{0, 0}, {0, -Sin[th] Cos[th]}}, {{0, Cot[th]}, {Cot[th], 0}}}; (* Gamma^C_AB on the unit sphere *)
covS = Table[dS[[a, b]] - Sum[GamS[[c, a, b]] Sang[[c]], {c, 2}], {a, 2}, {b, 2}];
SAB = (covS + Transpose[covS])/2;
gam = {{1, 0}, {0, Sin[th]^2}};
SupAB = Inverse[gam] . (SAB /. Complex[a_, b_] :> Complex[a, -b]) . Inverse[gam];
PT = Integrate[Expand[Sum[strip[Coefficient[EE[[2 + a, 2 + b]], lam, 1]] SupAB[[a, b]], {a, 2}, {b, 2}] Sin[th]],
               {th, 0, Pi}];

res = Map[Simplify[# /. bgrules /. psirule] &, {Pt, Pr, PT}];
Print["(tA) eps^0: ", Simplify[Coefficient[res[[1]], eps, 0]]];
Put[res, FileNameJoin[{DirectoryName[$InputFileName], "ht_axial_equations.m"}]];
Print["written ht_axial_equations.m"];
