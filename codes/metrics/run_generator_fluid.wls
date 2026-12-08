(* Chung's generator (Kerr_Eq_2033.nb cells 1-5: metric ansatz, Christoffels, Riemann, Ricci, Ricciud) plus a
   consistent anisotropic-fluid source, for METRICS on halo backgrounds (Documentation/metrics_solver.md, section 6).
   ASCII only (Greek via named characters).  Signature (+,-,-,-).  NB: t is a coordinate - never assign it.

   Matter (Fernandes & Cardoso 2025, Eq. 1, with pr = 0):
     T_ab = (En + P1) u_a u_b - P1 g_ab + (0 - P1) k_a k_b + (P2 - P1) s_a s_b,   u.u = 1, k.k = s.s = -1,
     background u^a = ut (1, 0, 0, G5/G4) (ZAMO), En, P1, P2 generic functions of (r, chi).
   Perturbation: Lagrangian displacement xi^a with the metric's prefactor Pm (Chung's h1 prefactor) and
     xi^t = 0,  xi^r = Pm/r h7 Y,
     xi^chi = Pm/r^2 [(1 - chi^2) Y' h8 + I m Y h9],  xi^phi = Pm/r^2 [I m Y h8/(1 - chi^2) - Y' h9]
     (h8: polar tangential part, h9: axial part).
     Dg = h + L_xi g;  Du^a = -u^a (u u Dg)/2;  du = Du - L_xi u;
     DEn = [En kk + (En + P1)(q - kk - ss) + (En + P2) ss] . Dg / 2  (anisotropic first law, q = uu - g^-1);
     DP1 = cs1 DEn, DP2 = cs2 DEn (cs1, cs2 functions of r, chi), Dpr = 0;  Eulerian d = D - xi.grad.
     Frame (Eulerian): k_a ∝ d_a r - (u.dr) u_a;  s^a ∝ phi^a - (u.phi) u^a + (k.phi) k^a;  both unit.
   Equations: O(eps) part of  R^j_a - 8 pi (T^j_a - delta^j_a T/2)  for Chung's ten (j <= a) pairs, Y'' eliminated,
   divided by the full wave prefactor and made polynomial with Together -> Numerator.  Saved: Eq_fluid.mx *)
cells = NotebookImport[FileNameJoin[{DirectoryName[$InputFileName], "Kerr_Eq_2033.nb"}], "Input" -> "HeldExpression"];
Do[Module[{secs}, secs = First@AbsoluteTiming[ReleaseHold[cells[[i]]]]; Print["cell ", i, " done in ", Round[secs, 0.1], " s"]], {i, 1, 5}];

chi = \[Chi]; ph = \[Phi]; om = \[Omega]; ep = \[Epsilon]; ell = \[ScriptL];
rhoH = Subscript[\[Rho], H]; rhoI = Subscript[\[Rho], Infinity]; OmH = Subscript[\[CapitalOmega], H];
G[i_] := Subscript[G, i][r, chi];
g0 = gdd /. ep -> 0;
hh = D[gdd, ep] /. ep -> 0;
gi0 = Inverse[g0];
wave = Exp[I om r] r^(I 2 M om + rhoI + 1) ((r - rp)/r)^(-I (om - m OmH) (rp/b) - rhoH) Exp[I m ph - I om t];
Pm = wave;
xiU = {0, Pm/r Subscript[h, 7][r] Y[chi],
       Pm/r^2 ((1 - chi^2) Y'[chi] Subscript[h, 8][r] + I m Y[chi] Subscript[h, 9][r]),
       Pm/r^2 (I m Y[chi] Subscript[h, 8][r]/(1 - chi^2) - Y'[chi] Subscript[h, 9][r])};
lieG[v_, g_] := Table[Sum[v[[c]] D[g[[a, bb]], x[[c]]] + g[[c, bb]] D[v[[c]], x[[a]]] + g[[a, c]] D[v[[c]], x[[bb]]], {c, 4}], {a, 4}, {bb, 4}];
lieV[v_, u_] := Table[Sum[v[[c]] D[u[[a]], x[[c]]] - u[[c]] D[v[[a]], x[[c]]], {c, 4}], {a, 4}];
ut = 1/Sqrt[G[1] + G[5]^2/G[4]];
u0 = ut {1, 0, 0, G[5]/G[4]};
Dg = hh + lieG[xiU, g0];
Du = -u0 (u0 . Dg . u0)/2;
du = Du - lieV[xiU, u0];
k0 = {0, 1/Sqrt[G[2]], 0, 0}; s0 = {0, 0, 0, 1/Sqrt[G[4]]};
q0 = Outer[Times, u0, u0] - gi0;
En = En0[r, chi]; P1 = P10[r, chi]; P2 = P20[r, chi];
DEn = (En Total[Outer[Times, k0, k0] Dg, 2] + (En + P1) Total[(q0 - Outer[Times, k0, k0] - Outer[Times, s0, s0]) Dg, 2]
       + (En + P2) Total[Outer[Times, s0, s0] Dg, 2])/2;
grad[f_] := Sum[xiU[[c]] D[f, x[[c]]], {c, 4}];
dEn = DEn - grad[En]; dP1 = cs1[r, chi] DEn - grad[P1]; dP2 = cs2[r, chi] DEn - grad[P2];
(* perturbed objects, first order in ep *)
guP = gi0 - ep gi0 . hh . gi0;
uP = u0 + ep du; uPd = gdd . uP;
kt = {0, 1, 0, 0} - uP[[2]] uPd;
kPd = kt/Sqrt[-(kt . guP . kt)]; kP = guP . kPd;
st = {0, 0, 0, 1} - uPd[[4]] uP + kPd[[4]] kP;
sP = st/Sqrt[-(st . gdd . st)]; sPd = gdd . sP;
EnP = En + ep dEn; P1P = P1 + ep dP1; P2P = P2 + ep dP2;
TP = (EnP + P1P) Outer[Times, uPd, uPd] - P1P gdd - P1P Outer[Times, kPd, kPd] + (P2P - P1P) Outer[Times, sPd, sPd];
dTdd = D[TP, ep] /. ep -> 0;
T0dd = TP /. ep -> 0;
(* mixed source to first order: S^j_a = 8 pi (T^j_a - delta T / 2) *)
Tud1 = gi0 . dTdd - gi0 . hh . gi0 . T0dd;
tr1 = Tr[Tud1];
Src = 8 Pi (Tud1 - IdentityMatrix[4] tr1/2);
Print["matter source built"];

legY2 = Derivative[2][Y][chi] -> (2 chi Derivative[1][Y][chi] - (ell (ell + 1) - m^2/(1 - chi^2)) Y[chi])/(1 - chi^2);
legY3 = D[Derivative[2][Y][chi], chi] -> D[(2 chi Derivative[1][Y][chi] - (ell (ell + 1) - m^2/(1 - chi^2)) Y[chi])/(1 - chi^2), chi];
pairs = {{1, 1}, {1, 2}, {1, 3}, {1, 4}, {2, 2}, {2, 3}, {2, 4}, {3, 3}, {3, 4}, {4, 4}};
Eq = Table[
   Module[{j = pr[[1]], a = pr[[2]], e, secs},
     secs = First@AbsoluteTiming[
        e = Normal[SeriesCoefficient[Series[Ricciud[[j, a]], {ep, 0, 1}], 1]] - Src[[j, a]];
        e = (e /. legY3) /. legY2;
        e = PowerExpand[e/wave];
        e = Together[e];
        e = Numerator[e]];
     Print["Eq", j, a, " done in ", Round[secs, 0.1], " s; LeafCount ", LeafCount[e]];
     e], {pr, pairs}];
DumpSave["Eq_fluid.mx", Eq];
Print["saved Eq_fluid.mx"];
