(* Background fluid of Chung's metric from G = 8 pi T (signature +,-,-,-): En = T_ab u^a u^b, P1 = T_ab e^a e^b (e along
   chi), P2 = T_ab s^a s^b (s along phi), PR = T_ab k^a k^b (should vanish), with u the ZAMO, and first derivatives.
   Output bg_fluid.json: name -> CForm in jets G{i}x{ab} (a + b <= 3), r, CHI.  ASCII only. *)
x = {t, r, chi, ph};
gdd = {{G1[r, chi], 0, 0, G5[r, chi]}, {0, -G2[r, chi], 0, 0}, {0, 0, -G3[r, chi], 0}, {G5[r, chi], 0, 0, -G4[r, chi]}};
guu = Inverse[gdd];
Gam = Table[Sum[guu[[k, a]] (D[gdd[[a, i]], x[[j]]] + D[gdd[[a, j]], x[[i]]] - D[gdd[[j, i]], x[[a]]]), {a, 4}]/2, {k, 4}, {j, 4}, {i, 4}];
Ric = Table[Sum[D[Gam[[a, i, k]], x[[a]]] - D[Gam[[a, i, a]], x[[k]]] + Sum[Gam[[a, b, a]] Gam[[b, i, k]] - Gam[[a, k, b]] Gam[[b, a, i]], {b, 4}], {a, 4}], {i, 4}, {k, 4}];
Rs = Sum[guu[[i, k]] Ric[[i, k]], {i, 4}, {k, 4}];
Tdd = (Ric - gdd Rs/2)/(8 Pi);
ut = 1/Sqrt[G1[r, chi] + G5[r, chi]^2/G4[r, chi]];
u = ut {1, 0, 0, G5[r, chi]/G4[r, chi]};
e = {0, 0, 1/Sqrt[G3[r, chi]], 0}; s = {0, 0, 0, 1/Sqrt[G4[r, chi]]}; k = {0, 1/Sqrt[G2[r, chi]], 0, 0};
q = <|"En" -> u . Tdd . u, "P1" -> e . Tdd . e, "P2" -> s . Tdd . s, "PR" -> k . Tdd . k|>;
rule = {Derivative[da_, db_][G_][r, chi] :> ToExpression[ToString[G] <> "x" <> ToString[da] <> ToString[db]],
        G_[r, chi] :> ToExpression[ToString[G] <> "x00"] /; MemberQ[{G1, G2, G3, G4, G5}, G], chi -> CHI};
out = <||>;
KeyValueMap[Function[{name, expr},
   out[name <> "_00"] = ToString[expr /. rule, CForm];
   out[name <> "_10"] = ToString[D[expr, r] /. rule, CForm];
   out[name <> "_01"] = ToString[D[expr, chi] /. rule, CForm]], q];
Export["bg_fluid.json", out, "JSON"];
Print["wrote bg_fluid.json: ", Keys[out]];
