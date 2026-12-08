(* Export Chung's linearised field equations (Eq_2033.mx) as Python-evaluable coefficient pieces.
   ASCII-only on purpose: Greek letters typed literally are NOT read as \[Chi] etc. by wolframscript.

   Each equation is linear in h_k^(j)(r) (k = 1..6, j = 0..2) and in Y^(s)(chi) (s = 0, 1):
       Eq_a = Sum_{k,j,s} c[a,k,j,s] h_k^(j)(r) Y^(s)(chi),
   and each coefficient is split into its polynomial pieces in w (<= 2) and ell (<= 2) by differentiation:
       c = Sum_{p,q} w^p ell^q c[p,q].     Python checks the reconstruction numerically. *)
Get["Eq_2033.mx"];
Print["loaded Eq: ", Length[Eq], " equations; LeafCount ", LeafCount /@ Eq];
Print["Y'' eliminated: ", FreeQ[Eq, Derivative[2][Y]] && FreeQ[Eq, Derivative[3][Y]]];

chi = \[Chi]; ell = \[ScriptL]; om = \[Omega];
(* the notebook divided out e^{i w r} but left e^{-i w t}, written as E^(-I r w + I (r - t) w): a common factor; t -> 0 *)
eq0 = Eq /. t -> 0;
Print["exponentials left after t -> 0: ", Union@Cases[eq0, Power[E, _], Infinity]];
(* every equation is (+-1) * r^(-rhoH - I (w - m OmH) rp/b) * (big factor with integer powers only):
   the overall r-power carries w in its exponent and is dropped exactly (the equations are homogeneous) *)
stripFactor[e_] := If[Head[e] === Times, Select[e, ! MatchQ[#, Power[r, ex_] /; ! IntegerQ[ex]] && # =!= -1 &], e];
eq0 = stripFactor /@ eq0;
Print["overall r-powers removed; remaining non-integer r-powers: ", Union@Cases[eq0, Power[r, ex_] /; ! IntegerQ[ex] :> ex, Infinity]];

markers = Flatten@Table[{Subscript[h, k][r] -> HH[k, 0], Derivative[1][Subscript[h, k]][r] -> HH[k, 1],
                         Derivative[2][Subscript[h, k]][r] -> HH[k, 2]}, {k, 1, 6}];
ymarkers = {Derivative[1][Y][chi] -> YY[1], Y[chi] -> YY[0]};
eqm = (eq0 /. markers) /. ymarkers;
Print["leftover h or Y: ", ! FreeQ[eqm, Subscript[h, _]] || ! FreeQ[eqm, Y]];
Print["non-integer powers of (r - rp) left: ", Union@Cases[eqm, Power[r - rp, e_] /; ! IntegerQ[e] :> e, Infinity]];

grule = {Subscript[G, i_][r, chi] :> Symbol["G" <> ToString[i] <> "x00"],
         Derivative[da_, db_][Subscript[G, i_]][r, chi] :> Symbol["G" <> ToString[i] <> "x" <> ToString[da] <> ToString[db]]};
prule = {Subscript[\[Rho], H] -> rhoH, Subscript[\[Rho], Infinity] -> rhoI, Subscript[\[CapitalOmega], H] -> OmH,
         ell -> ELL, chi -> CHI, om -> W};
piece[c_, p_, q_] := (D[D[c, {om, p}] /. om -> 0, {ell, q}] /. ell -> 0)/(p! q!);

out = <||>; used = {}; maxdeg = <|"w" -> 0, "ell" -> 0|>;
Do[
  c = D[eqm[[a]], HH[k, j], YY[s]];
  If[c =!= 0,
    Do[cp = piece[c, pp, qq];
       If[cp =!= 0,
         cp = (cp /. grule) /. prule;
         used = Union[used, Cases[cp, _Symbol, Infinity]];
         maxdeg["w"] = Max[maxdeg["w"], pp]; maxdeg["ell"] = Max[maxdeg["ell"], qq];
         out[StringJoin[ToString /@ Riffle[{a, k, j, s, pp, qq}, "_"]]] = ToString[cp, CForm]],
       {pp, 0, 2}, {qq, 0, 2}]],
  {a, 1, 10}, {k, 1, 6}, {j, 0, 2}, {s, 0, 1}];
Print["non-zero coefficient pieces: ", Length[out], "   max degree used: ", maxdeg];
Print["symbols used: ", used];
Export["eqs_2033_coeffs.json", out, "JSON"];
Print["wrote eqs_2033_coeffs.json  (", Round[FileByteCount["eqs_2033_coeffs.json"]/10.^6, 0.01], " MB)"];
