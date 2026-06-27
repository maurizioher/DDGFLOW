import os
import pathlib
import pandas as pd
import argparse
"""

ΔΔGFLOW pipeline, 2026.
Author: Maurizio Hernández Díaz.
Description:
------------
This script acts as a linker between binding site prediction with P2RANK and structural docking.
It extracts the highest-scoring pocket center coordinates calculated by P2Rank, maps them to the structured grid setup,
and generates a standardized configuration file (`_conf.txt`) optimized for AutoDock Vina docking.

Inputs:
-------
* Structural Code (--code / -c): Target unique enzyme identifier.
* Ligand Reference (--ligand / -l): Unique molecular label matching preparation formats.
* P2Rank Table: Predicted cavity metadata (*_predictions.csv) residing in the project tree.

Outputs:
--------
* Docking Parameters: A fully parameterized configuration file (*_conf.txt) containing receptor, ligand, box coordinates (center and size), and execution parameters.

CITATION:
--------
rivak R, Hoksza D. P2Rank: machine learning based tool for rapid and accurate prediction of ligand binding sites from protein structure. Journal of Cheminformatics. 2018 Aug.

"""
def main():
#--------------ARGUMENTS---------------------
    parser = argparse.ArgumentParser(description="ENERGY PREDICTION PIPELINE - Step 1-Docking")
    parser.add_argument("--code", "-c", type=str, help="Enzyme code:(example: 1CUS 3)")
    parser.add_argument("--ligand", "-l", type=str, help="Ligand name")
    args = parser.parse_args()
#--------------PATHS AND FILES TO PARSE---------------------
    input_dir= pathlib.Path(f"../Input_files/Docking_{args.code}")
    enzyme_path= input_dir/args.code
    ligand_path= input_dir/args.ligand
    p2rank_results= input_dir/"P2rank_results"/f"{args.code}_cleaned_BEST.pdb_predictions.csv"
    enzyme_pdbqt_path = enzyme_path.with_suffix('.pdbqt')
    ligand_pdbqt_path = ligand_path.with_suffix('.pdbqt')
    config_path= input_dir/f"{args.code}_conf.txt"
#--------------PARSING---------------------
    df=pd.read_csv(p2rank_results)
    df.columns=df.columns.str.strip()
    pocket_1=df.iloc[0]
    x=pocket_1["center_x"]
    y=pocket_1["center_y"]
    z=pocket_1["center_z"]
#--------------CONFIG OUTPUT FILE---------------------
    with open(config_path, "w") as f:
        f.write(f"receptor ={enzyme_pdbqt_path}\n")
        f.write(f"ligand ={ligand_pdbqt_path}\n")
        f.write(f"center_x = {x}\n")
        f.write(f"center_y = {y}\n")
        f.write(f"center_z = {z}\n")
        f.write(f"size_x = 20.0\n")
        f.write(f"size_y = 20.0\n")
        f.write(f"size_z = 20.0\n")
        f.write("exhaustiveness = 8\n") 
        f.write("energy_range = 3\n")
    print("Your config.txt file is ready for docking!")

if __name__ == "__main__":
    main()
     
        








