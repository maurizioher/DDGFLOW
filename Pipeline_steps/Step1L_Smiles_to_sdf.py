

"""
ΔΔGFLOW Pipeline: Chemical Informatics Engine (SMILES to 3D SDF Converter)
Author: Maurizio Hernández Díaz (2026)
Description:
------------
This module serves as the initial step in the ligand preparation pipeline within 
the ΔΔGFLOW framework. It parses a 1D structural SMILES string, maps its specific 
connectivity, adds explicit hydrogens, and computes a reliable 3D coordinate set 
using RDKit.

To ensure physical realism and relieve steric clashes prior to downstream docking 
parameterization, the generated ensemble undergoes a full-atom energy minimization 
driven by the MMFF94 force field. The resulting optimal structure is exported as a 
standard structured data file (.sdf) under the corresponding project directory trees.

Key functionalities include:
1. Validation and chemical parsing of 1D SMILES inputs into RDKit molecular graphs.
2. Explicit protonation and full-atom representation setup (AddHs).
Inputs:
-------
* Identification Tag (--name): Unique moniker mapping for the non-polymeric compound.
* Chemical String (--smiles): High-fidelity canonical or isomeric SMILES representation.
Outputs:
--------
* Tridimensional Conformer: A clean, force-field minimized coordinate model (*.sdf).

Citation:
---------
For RDKit chemical informatics framework:
RDKit: Open-source cheminformatics. https://www.rdkit.org
"""


import argparse
from rdkit import Chem
import os
from rdkit.Chem import AllChem


def convert_smiles_to_sdf(name, smiles):
    print(f"[*] Processing Ligand {name}")

    #Create the new output directory
    base_output= "../Input_files"
    output_dir =os.path.join(base_output, f"Ligand_{name}")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    
    # 1.Create the molecule from an   SMILES string
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"[!] Error: Invalid SMILES from the liganf{name}")
        return

    #Add the hydrogens
    mol=Chem.AddHs(mol)

    #Generate the 3D conformers 
    print(f"[*] Generating the 3D conformers")
    params = AllChem.ETKDGv3()
    params.randomSeed = 42

    embed_status = AllChem.EmbedMolecule(mol, params)
    if embed_status != 0:
        print(f"[!]")
        return

    optimization_status = AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    if optimization_status == 0:
        print("[*] Energy minimization successful (Converged).")
    elif optimization_status == 1:
        print("[!] Warning: Optimization did not converge in 500 iterations.")
    else:
        print("[!] Error: MMFF94 force field not available for this molecule.")


    file_path = os.path.join(output_dir, f"{name}.sdf")
    mol.SetProp("_Name", name)

    writer = Chem.SDWriter(file_path)
    writer.write(mol)
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transforms  SMILES to SDF.")
    parser.add_argument("--name", type=str, required=True, help="LIGAND NAME(ej: BHET)")
    parser.add_argument("--smiles", type=str, required=True, help="SMILES STRING")
    
    args = parser.parse_args()
    
    convert_smiles_to_sdf(args.name, args.smiles)