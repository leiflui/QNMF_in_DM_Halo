(* Export the fluid-closure equations (Eq_fluid.mx from run_generator_fluid.wls) as coefficient pieces, like
   export_eqs.wls but for nine unknown functions (h7..h9: fluid displacement) and the background matter symbols.
   The wave prefactor was already divided out in the generator.  ASCII only.  Output eqs_fluid_coeffs.json. *)
Get["Eq_fluid.mx"];
Print["loaded Eq: ", Length[Eq], " equations; LeafCount ", LeafCount /@ Eq];
chi = \[Chi]; ell = \[ScriptL]; om = \[Omega];
Print["t or phi left: ", ! FreeQ[Eq, t] || ! FreeQ[Eq, \[Phi]], ";  exponentials left: ", Union@Cases[Eq, Power[E, _], Infinity]];
Print["non-integer powers of r left: ", Union@Cases[Eq, Power[r, ex_] /; ! IntegerQ[ex] :> ex, Infinity],
      ";  of (r - rp): ", Union@Cases[Eq, Power[r - rp, ex_] /; ! IntegerQ[ex] :> ex, Infinity]];
markers = Flatten@Table[{Subscript[h, k][r] -> HH[k, 0], Derivative[1][Subscript[h, k]][r] -> HH[k, 1],
                         Derivative[2][Subscript[h, k]][r] -> HH[k, 2]}, {k, 1, 9}];
ymarkers = {Derivative[1][Y][chi] -> YY[1], Y[chi] -> YY[0]};
eqm = (Eq /. markers) /. ymarkers;
Print["leftover h or Y: ", ! FreeQ[eqm, Subscript[h, _]] || ! FreeQ[eqm, Y]];
grule = {Subscript[G, i_][r, chi] :> Symbol["G" <> ToString[i] <> "x00"],
         Derivative[da_, db_][Subscript[G, i_]][r, chi] :> Symbol["G" <> ToString[i] <> "x" <> ToString[da] <> ToString[db]],
         (f : En0 | P10 | P20 | cs1 | cs2)[r, chi] :> Symbol[ToString[f] <> "x00"],
         Derivative[da_, db_][f : En0 | P10 | P20 | cs1 | cs2][r, chi] :> Symbol[ToString[f] <> "x" <> ToString[da] <> ToString[db]]};
prule = {Subscript[\[Rho], H] -> rhoH, Subscript[\[Rho], Infinity] -> rhoI, Subscript[\[CapitalOmega], H] -> OmH,
         ell -> ELL, chi -> CHI, om -> W};
piece[c_, p_, q_] := (D[D[c, {om, p}] /. om -> 0, {ell, q}] /. ell -> 0)/(p! q!);
out = <||>; used = {}; maxdeg = <|"w" -> 0, "ell" -> 0|>;
degw = Max[Exponent[#, om] & /@ eqm]; degl = Max[Exponent[#, ell] & /@ eqm];
Print["max degree in w: ", degw, ", in ell: ", degl];
Do[
  c = D[eqm[[a]], HH[k, j], YY[s]];
  If[c =!= 0,
    Do[cp = piece[c, pp, qq];
       If[cp =!= 0,
         cp = (cp /. grule) /. prule;
         used = Union[used, Cases[cp, _Symbol, Infinity]];
         maxdeg["w"] = Max[maxdeg["w"], pp]; maxdeg["ell"] = Max[maxdeg["ell"], qq];
         out[StringJoin[ToString /@ Riffle[{a, k, j, s, pp, qq}, "_"]]] = ToString[cp, CForm]],
       {pp, 0, degw}, {qq, 0, degl}]],
  {a, 1, 10}, {k, 1, 9}, {j, 0, 2}, {s, 0, 1}];
Print["non-zero coefficient pieces: ", Length[out], "   max degree used: ", maxdeg];
Print["symbols used: ", used];
Export["eqs_fluid_coeffs.json", out, "JSON"];
Print["wrote eqs_fluid_coeffs.json  (", Round[FileByteCount["eqs_fluid_coeffs.json"]/10.^6, 0.01], " MB)"];
