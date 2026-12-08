#!/usr/bin/env wolframscript
(* Which unknowns/derivatives appear in the projected axial equations {Pt, Pr, PT} at O(eps^0) and O(eps^1)?
   Decides the elimination order for the reduction to a master equation.  ASCII only. *)
res = Get[FileNameJoin[{DirectoryName[$InputFileName], "ht_axial_equations.m"}]];
names = {"(tA)", "(rA)", "(AB)"};
vars = {h0[r], h0'[r], h0''[r], h1[r], h1'[r], h1''[r], U[r], U'[r], U''[r]};
Do[
  Do[
    e = Coefficient[Expand[res[[k]]], eps, o];
    Print[names[[k]], " eps^", o, ": contains ", Select[vars, ! FreeQ[e, #] &],
          "   W-derivs: ", Union[Cases[e, Derivative[n_][W][r] :> n, Infinity], If[FreeQ[e, W[r]], {}, {0}]],
          "   psi: ", ! FreeQ[e, psi[r]]],
    {o, 0, 1}],
  {k, 3}];
