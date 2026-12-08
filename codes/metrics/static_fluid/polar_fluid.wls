(* Static spherical Einstein-cluster background, POLAR perturbations with a consistent anisotropic-fluid closure.
   ASCII only.  Signature (-,+,+,+).
   Background: ds^2 = -A dt^2 + B dr^2 + r^2 dOmega^2;  T_{mu nu} = (e + pt) u u + pt g + (pr - pt) k k, pr = 0.
   Fluid perturbation: Lagrangian displacement xi^r = X, xi^th = V dY/dth / r^2 (m = 0), xi^t = xi^ph = 0.
     Dg = h + L_xi g;  Du^mu = u^mu u^a u^b Dg_ab / 2;  du = Du - L_xi u.
     De = -(e + pr) k k Dg / 2 - (e + pt) Pi_t Dg / 2   (anisotropic first law; Pi_t = tangential projector)
     Dpr = 0, Dpt = cs2 De;  Eulerian d = D - xi^r d/dr.
     Anisotropy frame (Eulerian): k_mu ∝ d_mu r + (u.dr) u_mu, unit.
   Equations: dG_{mu nu} - 8 pi dT_{mu nu} = 0; seven radial equations (tt, tr, rr, t-theta, r-theta, angular trace,
   angular tracefree).  Unknowns, peeled as in Chung's ansatz with rhoI = 1, rhoH = 0 and
   P = e^{i w r} r^{2 i M w} ((r - rp)/r)^(-i w/(2 kap)):
     h_tt = P r f1 Y, h_tr = P r ((r-rp)/r)^-1 f2 Y, h_rr = P r ((r-rp)/r)^-2 f3 Y, h_thth = P r^2 f4 Y (h_phph = sin^2 h_thth),
     X = P f5 Y,  V = P r f6.
   Output: static_fluid/polar_L<l>.json : key "a_k_j" -> CForm of the coefficient of f_k^(j) in equation a
   (a = 1..7, k = 1..6, j = 0..2), as a polynomial in w (kept symbolic W). *)
L = ToExpression[$ScriptCommandLine[[-1]]];
X4 = {t, r, th, ph};
g0 = DiagonalMatrix[{-A[r], B[r], r^2, r^2 Sin[th]^2}];
christ[g_] := Module[{gi = Inverse[g]}, Table[Sum[gi[[a, d]] (D[g[[d, b]], X4[[c]]] + D[g[[d, c]], X4[[b]]] - D[g[[b, c]], X4[[d]]]), {d, 4}]/2, {a, 4}, {b, 4}, {c, 4}]];
ricci[g_] := Module[{G = christ[g]}, Table[Sum[D[G[[a, b, c]], X4[[a]]] - D[G[[a, b, a]], X4[[c]]] + Sum[G[[a, a, d]] G[[d, b, c]] - G[[a, c, d]] G[[d, b, a]], {d, 4}], {a, 4}], {b, 4}, {c, 4}]];
einstein[g_] := Module[{R = ricci[g], gi = Inverse[g]}, R - g Tr[gi . R]/2];

Y = LegendreP[L, Cos[th]]; E1 = Exp[-I w t];
P = Exp[I w r] r^(2 I M w) ((r - rp)/r)^(-I w/(2 kap));
h = ConstantArray[0, {4, 4}];
h[[1, 1]] = P r f1[r] Y E1;
h[[1, 2]] = h[[2, 1]] = P r ((r - rp)/r)^-1 f2[r] Y E1;
h[[2, 2]] = P r ((r - rp)/r)^-2 f3[r] Y E1;
h[[3, 3]] = P r^2 f4[r] Y E1; h[[4, 4]] = Sin[th]^2 P r^2 f4[r] Y E1;
xi = {0, P f5[r] Y E1, P r f6[r] D[Y, th] E1/r^2, 0};           (* xi^mu *)

(* ---- matter model, as a function of the metric g and fluid data *)
Gam0 = christ[g0];
lie[vec_, T2_] := Table[Sum[vec[[c]] D[T2[[a, b]], X4[[c]]] + T2[[c, b]] D[vec[[c]], X4[[a]]] + T2[[a, c]] D[vec[[c]], X4[[b]]], {c, 4}], {a, 4}, {b, 4}];   (* L_xi of a (0,2) tensor *)
lieU[vec_, U_] := Table[Sum[vec[[c]] D[U[[a]], X4[[c]]] - U[[c]] D[vec[[a]], X4[[c]]], {c, 4}], {a, 4}];                               (* L_xi of a vector *)
u0 = {1/Sqrt[A[r]], 0, 0, 0};
Dg = h + lie[xi, g0];                                       (* Lagrangian metric perturbation *)
Du = u0 (u0 . Dg . u0)/2;
du = Du - lieU[xi, u0];                                     (* Eulerian du^mu *)
kvec0 = {0, 1/Sqrt[B[r]], 0, 0};                           (* k^mu background *)
ku0 = g0 . kvec0;
qProj = Inverse[g0] + Outer[Times, u0, u0];                (* q^{ab} *)
PiT = qProj - Outer[Times, kvec0, kvec0];                  (* tangential projector ^{ab} *)
De = -(e[r] + 0) (kvec0 . Dg . kvec0)/2 - (e[r] + pt[r]) Total[PiT Dg, 2]/2;
dens = De - xi[[2]] e'[r];
dpt = cs2 De - xi[[2]] pt'[r];
dpr = 0;
(* perturbed quantities as full objects to linearise: u_mu, k_mu in the perturbed metric *)
gP = g0 + eps h;
uUp = u0 + eps du;
uLo = gP . uUp;
urP = uUp[[2]];
kt = {0, 1, 0, 0} + urP uLo;                               (* d_mu r + (u.dr) u_mu *)
kLo = kt/Sqrt[kt . Inverse[gP] . kt];
eP = e[r] + eps dens; ptP = pt[r] + eps dpt; prP = eps dpr;
TP = (eP + ptP) Outer[Times, uLo, uLo] + ptP gP + (prP - ptP) Outer[Times, kLo, kLo];
dT = D[TP, eps] /. eps -> 0;
dG = D[einstein[g0 + eps h], eps] /. eps -> 0;
EQ = dG - 8 Pi dT;
(* background consistency (not assumed): report G - 8 pi T at eps = 0 in terms of A, B, e, pt *)
bgres = Simplify[einstein[g0] - 8 Pi ((e[r] + pt[r]) Outer[Times, g0 . u0, g0 . u0] + pt[r] g0 + (0 - pt[r]) Outer[Times, ku0, ku0])];
Print["background residual (tt, rr, thth) must vanish for a solution: ", Simplify[{bgres[[1, 1]], bgres[[2, 2]], bgres[[3, 3]]}]];

(* ---- radial equations: strip exp(-i w t), P and the angular structure *)
strip[x_] := Simplify[PowerExpand[x/(E1 P)]];
ang = {Y, D[Y, th], Y, D[Y, th]};
getRad[comp_, angf_] := Simplify[(strip[comp]/angf) /. th -> 7/10];   (* the ratio is theta-free; evaluate to be safe *)
radTT = getRad[EQ[[1, 1]], Y]; radTR = getRad[EQ[[1, 2]], Y]; radRR = getRad[EQ[[2, 2]], Y];
radTH = getRad[EQ[[1, 3]], D[Y, th]]; radRH = getRad[EQ[[2, 3]], D[Y, th]];
(* angular block: thth = a Y + b (d2Y - cot dY)...; use trace (thth + phph/sin^2) and tracefree (thth - phph/sin^2) *)
trace = strip[EQ[[3, 3]] + EQ[[4, 4]]/Sin[th]^2]; tfree = strip[EQ[[3, 3]] - EQ[[4, 4]]/Sin[th]^2];
tfAng = D[Y, th, th] - Cot[th] D[Y, th];
radTrace = Simplify[(trace - Coefficient[0, x]) ]; 
(* the trace part may contain both Y and tfAng pieces; project by two theta values *)
proj[expr_, a1_, a2_] := Module[{s1 = 7/10, s2 = 13/10, sol, ca, cb},
   sol = Solve[{(expr /. th -> s1) == ca (a1 /. th -> s1) + cb (a2 /. th -> s1), (expr /. th -> s2) == ca (a1 /. th -> s2) + cb (a2 /. th -> s2)}, {ca, cb}][[1]];
   Simplify[{ca, cb} /. sol]];
{trY, trTF} = proj[trace, Y, tfAng];
{tfY, tfTF} = proj[tfree, Y, tfAng];
Print["angular trace: tracefree component vanishes? ", Simplify[trTF] === 0, ";  tracefree eq: Y component vanishes? ", Simplify[tfY] === 0];
eqs = {radTT, radTR, radRR, radTH, radRH, trY, tfTF};
funcs = {f1, f2, f3, f4, f5, f6};
out = <||>;
Do[Do[Do[
   c = Coefficient[Expand[eqs[[a]]], Derivative[j][funcs[[k]]][r]];
   c = Simplify[c /. {Derivative[_][f1 | f2 | f3 | f4 | f5 | f6][r] :> 0, (f1 | f2 | f3 | f4 | f5 | f6)[r] :> 0}];
   If[c =!= 0, out[StringJoin[ToString /@ Riffle[{a, k, j}, "_"]]] =
       ToString[c /. {w -> W, A[r] -> A0, A'[r] -> A1, A''[r] -> A2, B[r] -> B0, B'[r] -> B1, B''[r] -> B2,
                       e[r] -> e0, e'[r] -> e1, pt[r] -> pt0, pt'[r] -> pt1}, CForm]],
   {j, 0, 2}], {k, 1, 6}], {a, 1, 7}];
(* sanity: every equation must be rebuilt exactly from its coefficients *)
rebuilt = Table[Sum[Coefficient[Expand[eqs[[a]]], Derivative[j][funcs[[k]]][r]] Derivative[j][funcs[[k]]][r], {k, 6}, {j, 0, 2}], {a, 7}];
Print["reconstruction exact: ", Simplify[Expand[eqs - rebuilt]] === Table[0, {7}]];
Print["coefficients exported: ", Length[out]];
Export["polar_L" <> ToString[L] <> ".json", out, "JSON"];
Print["wrote polar_L", L, ".json"];
