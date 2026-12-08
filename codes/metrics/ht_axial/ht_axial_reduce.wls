#!/usr/bin/env wolframscript
(* Reduce the projected axial equations {(tA), (rA), (AB)} (ht_axial_equations.m) to one master equation for
     Psi = sqrt(A/B) h1 / r = F h1 / r,   F = e^psi (1 - 2m/r) = dr/dr*,
   to O(eps).  (rA) and (AB) contain no fluid velocity, so they close on (h0, h1); (tA) only fixes U.
     1. (rA) -> h0' = G[h0, h1]                     (to O(eps))
     2. (AB) with h0' -> G  ->  h0 = H[h1, h1']    (to O(eps))
     3. d/dr H = G[H, h1]  ->  second-order ODE for h1, then h1 = r Psi / F.
   Normalised so that the eps^0 part is F^2 Psi'' + F F' Psi' + (w^2 - V) Psi; CHECK: V must equal Cardoso et al.'s
   f [l(l+1)/r^2 - 6m/r^3 + m'/r^2], f = e^{2 psi}(1 - 2m/r), l = 2.
   Output (ht_axial_master.m): {c2, c1, c0} = eps^1 coefficients of Psi'', Psi', Psi, each a list over powers w^-2 .. w^2, with
   m -> m0, m' -> m1, m'' -> m2, psi -> ps, W -> W0, W' -> W1.  ASCII only. *)
dir = DirectoryName[$InputFileName];
res = Get[FileNameJoin[{dir, "ht_axial_equations.m"}]];
tr[e_] := Normal[Series[e, {eps, 0, 1}]];
psir = {psi'[r] -> m'[r]/(r - 2 m[r]), psi''[r] -> D[m'[r]/(r - 2 m[r]), r]};
Wr = {W''[r] -> W'[r] (m'[r]/(r - 2 m[r]) - 4/r)};
{EtA, ErA, EAB} = res /. Wr;

(* 1. h0' from (rA) *)
G = tr[h0'[r] /. Solve[ErA == 0, h0'[r]][[1]]];
(* 2. h0 from (AB) with h0' eliminated *)
AB2 = tr[EAB /. h0'[r] -> G];
H = tr[h0[r] /. Solve[AB2 == 0, h0[r]][[1]]];
Print["h0 = H[h1, h1'] found; contains h1'': ", ! FreeQ[H, h1''[r]]];
(* 3. consistency: H' = G[H] *)
ode = tr[D[H, r] - (G /. h0[r] -> H) /. psir /. Wr];
(* h1 = r Psi / F *)
F = Exp[psi[r]] (1 - 2 m[r]/r);
sub = {h1[r] -> r P[r]/F, h1'[r] -> D[r P[r]/F, r], h1''[r] -> D[r P[r]/F, {r, 2}]};
ode2 = tr[(ode /. sub) /. psir /. Wr];
(* normalise: eps^0 coefficient of P'' -> F^2 *)
cnorm = Simplify[Coefficient[Coefficient[ode2, eps, 0], P''[r]]];
ode3 = tr[ode2 F^2/cnorm /. psir];
e0 = Coefficient[ode3, eps, 0];
k2 = Simplify[Coefficient[e0, P''[r]] /. psir]; k1 = Simplify[Coefficient[e0, P'[r]] /. psir];
k0 = Simplify[Coefficient[e0, P[r]] /. psir];
Fp = D[F, r] /. psir;
Vcard = Exp[2 psi[r]] (1 - 2 m[r]/r) (6/r^2 - 6 m[r]/r^3 + m'[r]/r^2);
Print["CHECK eps^0:  P'' coeff - F^2 = ", Simplify[k2 - F^2], ";  P' coeff - F F' = ", Simplify[k1 - F Fp],
      ";  P coeff - (w^2 - V_Cardoso) = ", Simplify[k0 - (w^2 - Vcard)]];
e1 = Coefficient[ode3, eps, 1];
cs = Simplify[{Coefficient[e1, P''[r]], Coefficient[e1, P'[r]], Coefficient[e1, P[r]]} /. psir];
Print["eps^1 coefficients (P'', P', P) as polynomials in w:"];
rules = {m''[r] -> m2, m'[r] -> m1, m[r] -> m0, psi[r] -> ps, W'[r] -> W1, W[r] -> W0};
(* powers of w run from -2 to 2: the O(eps) terms carry 1/w (an earlier version kept only w^0..w^2 and silently lost
   them; its "degrees" print read {-1, -1, 1}) *)
Print["  min/max powers of w: ", Table[{Exponent[Expand[cs[[k]] w^4], w] - 4 - (Exponent[Expand[cs[[k]] w^4], w, Min] - Exponent[Expand[cs[[k]] w^4], w, Min]),
                                        Exponent[Expand[cs[[k]] w^4], w, Min] - 4}, {k, 3}]];
out = Table[Simplify[Coefficient[Expand[cs[[k]] w^2], w, p + 2]] /. rules, {k, 3}, {p, -2, 2}];
check = Simplify[Sum[out[[k]] [[p + 3]] w^p, {k, 1, 1}, {p, -2, 2}] - (cs[[1]] /. rules)];
Print["  reconstruction check (P'' coefficient): ", check];
Do[Print["  c", 3 - k, " = ", InputForm[out[[k]]]], {k, 3}];
Put[out, FileNameJoin[{dir, "ht_axial_master.m"}]];
Export[FileNameJoin[{dir, "ht_axial_master.txt"}], ToString[InputForm[out]], "Text"];
Print["written ht_axial_master.m / .txt"];
