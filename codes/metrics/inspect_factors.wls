Get["Eq_2033.mx"];
Do[
  e = Eq[[a]] /. t -> 0;
  fs = If[Head[e] === Times, List @@ e, {e}];
  Print["Eq ", a, ": ", Length[fs], " top-level factors; small ones: ",
    InputForm /@ Select[fs, LeafCount[#] < 60 &], "   big-factor LeafCounts: ", LeafCount /@ Select[fs, LeafCount[#] >= 60 &],
    "   non-integer r-powers inside big factor: ",
    Union@Cases[Select[fs, LeafCount[#] >= 60 &], Power[r, ex_] /; ! IntegerQ[ex] :> ex, Infinity]],
  {a, 1, 10}];
