Get["Eq_2033.mx"];
e = Eq[[2]];   (* one of the smaller equations *)
Print["heads containing h: ", Union@Cases[e, x_ /; ! FreeQ[x, h] && (MatchQ[x, _[r]] || MatchQ[x, Derivative[__][_][__]]), Infinity, 3] // Short[#, 20] &];
Print["distinct h-objects: ", InputForm /@ Union@Cases[e, (Subscript[h, _][_] | Derivative[_][Subscript[h, _]][_] | Derivative[__][Subscript[h, _]][__]), Infinity]];
Print["distinct Y-objects: ", InputForm /@ Union@Cases[e, (Y[_] | Derivative[_][Y][_]), Infinity]];
Print["other symbols: ", Union@Cases[e, _Symbol, Infinity]];
Print["top-level head: ", Head[e], "  length: ", Length[e]];
