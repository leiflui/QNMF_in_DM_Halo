Get["Eq_2033.mx"];
e = Eq[[2]];
markers = Flatten@Table[{Subscript[h, k][r] -> HH[k, 0], Derivative[1][Subscript[h, k]][r] -> HH[k, 1],
                         Derivative[2][Subscript[h, k]][r] -> HH[k, 2]}, {k, 1, 6}];
Print["rule 1: ", InputForm[markers[[1]]]];
Print["rule 2: ", InputForm[markers[[2]]]];
em = e /. markers;
Print["h left after markers: ", InputForm /@ Union@Cases[em, (Subscript[h, _][_] | Derivative[_][Subscript[h, _]][_]), Infinity]];
Print["HH present: ", Union@Cases[em, _HH, Infinity]];
Print["chi symbol in file equals Unicode chi here: ", SameQ[Symbol["\[Chi]"], χ]];
em2 = em /. {Derivative[1][Y][χ] -> YY[1], Y[χ] -> YY[0]};
Print["Y left: ", Union@Cases[em2, (Y[_] | Derivative[_][Y][_]), Infinity]];
Print["D wrt HH[4,1],YY[0] is zero? ", D[em2, HH[4, 1], YY[0]] === 0];
