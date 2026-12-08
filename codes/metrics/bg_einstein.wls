(* Mixed Einstein tensor G^mu_nu of Chung's background metric (signature +,-,-,-), for checking the library's fluid
   fields against G = 8 pi T.  ASCII only.  Output bg_einstein.json: "j_a" -> CForm in G{i}x{ab} jets and r, CHI. *)
x = {t, r, chi, ph};
gdd = {{G1[r, chi], 0, 0, G5[r, chi]}, {0, -G2[r, chi], 0, 0}, {0, 0, -G3[r, chi], 0}, {G5[r, chi], 0, 0, -G4[r, chi]}};
guu = Simplify[Inverse[gdd]];
Gam = Table[Sum[guu[[k, a]] (D[gdd[[a, i]], x[[j]]] + D[gdd[[a, j]], x[[i]]] - D[gdd[[j, i]], x[[a]]]), {a, 4}]/2, {k, 4}, {j, 4}, {i, 4}];
Ric = Table[Sum[D[Gam[[a, i, k]], x[[a]]] - D[Gam[[a, i, a]], x[[k]]] + Sum[Gam[[a, b, a]] Gam[[b, i, k]] - Gam[[a, k, b]] Gam[[b, a, i]], {b, 4}], {a, 4}], {i, 4}, {k, 4}];
Rs = Sum[guu[[i, k]] Ric[[i, k]], {i, 4}, {k, 4}];
Gud = Table[Sum[guu[[j, i]] (Ric[[i, a]] - gdd[[i, a]] Rs/2), {i, 4}], {j, 4}, {a, 4}];
rule = {Derivative[da_, db_][G_][r, chi] :> ToExpression[ToString[G] <> "x" <> ToString[da] <> ToString[db]],
        G_[r, chi] :> ToExpression[ToString[G] <> "x00"] /; MemberQ[{G1, G2, G3, G4, G5}, G], chi -> CHI};
out = <||>;
Do[e = Gud[[j, a]]; If[Simplify[e] =!= 0, out[ToString[j] <> "_" <> ToString[a]] = ToString[(e /. rule), CForm]], {j, 4}, {a, 4}];
Print["nonzero components: ", Keys[out]];
Export["bg_einstein.json", out, "JSON"];
