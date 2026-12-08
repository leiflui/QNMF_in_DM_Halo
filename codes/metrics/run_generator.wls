(* Run Chung's Kerr_Eq_2033.nb (input cells 1-26) and save Eq locally. Cell 27 (DumpSave to Chung's path) is skipped.
   NB: the notebook uses the global symbol t as a coordinate - never assign it here. *)
cells = NotebookImport[FileNameJoin[{DirectoryName[$InputFileName], "Kerr_Eq_2033.nb"}], "Input" -> "HeldExpression"];
Print["cells: ", Length[cells]];
Do[
  Module[{secs}, secs = First@AbsoluteTiming[ReleaseHold[cells[[i]]]];
    Print["cell ", i, " done in ", Round[secs, 0.1], " s"]],
  {i, 1, 26}];
DumpSave["Eq_2033.mx", Eq];
Put[Eq, "Eq_2033.m"];
Print["saved Eq_2033.mx and Eq_2033.m; LeafCount per equation: ", LeafCount /@ Eq];
