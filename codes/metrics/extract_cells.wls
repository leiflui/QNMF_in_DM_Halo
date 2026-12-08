cells = NotebookImport[FileNameJoin[{DirectoryName[$InputFileName], "Kerr_Eq_2033.nb"}], "Input" -> "HeldExpression"];
Print["input cells: ", Length[cells]];
str = StringRiffle[MapIndexed[
    "(* ==== cell " <> ToString[First[#2]] <> " ==== *)\n" <> ToString[#1, InputForm, PageWidth -> 200] &, cells], "\n\n"];
Export["Kerr_Eq_2033_cells.txt", str, "Text"];
Print["chars: ", StringLength[str]];
