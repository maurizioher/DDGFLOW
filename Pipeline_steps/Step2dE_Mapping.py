import argparse
from prody import *
import numpy as np

"""
ΔΔGFLOW Pipeline: Coordinate Mapping and Nomenclature Reconciliation Module (ProDy-Vina Bridge)
Author: Maurizio Hernández Díaz (2026)

Description:
------------
This script resolves the structural atom-name mismatch that occurs between molecular 
docking outputs (AutoDock Vina) and downstream energy calculation engines required for following steps (PyRosetta). 
When generating PDBQT lines via Meeko, an index map remark is recorded. This module parses 
that index table, builds an absolute mathematical bijection, and extracts the coordinates 
from the flexible Vina pose, mapping them onto the strict force-field atom nomenclatures 
defined in the Rosetta topology parameters (.params).

The resulting unified PDB output ensures that custom ligands contain identical name strings 
and atom counts across both internal topology trees and physical conformations, preventing 
PyRosetta compilation crashes during full-atom binding free energy calculations.

Key functionalities include:
1. Extraction and construction of structural index mapping dictionaries from Meeko PDBQT remarks.
2. Inversion and matching of spatial indexes to construct an alphanumeric lookup table.
3. Geometric parsing and re-ordering of tridimensional coordinate arrays via ProDy.
4. Harmonization of non-polymeric residue monickers into unified structural descriptors (LG1).
5. Automated file writing of force-field compliant macromolecular models (.pdb).

Inputs:
-------
* Mapping Reference (--map_pdbqt): Input parameter file containing the original REMARK INDEX MAP.
* Docked Coordinate (--vina_pdb): Single structural pose extracted from AutoDock Vina models.
* Parameter Topology (--parms_pdb): Baseline Rosetta-compliant PDB blueprint built alongside parameters.

Outputs:
--------
* Harmonized Structure (-o / default: Mapped_pose.pdb)

Citation:
---------

Diogo Santos-Martins, Yiran He, Jerome Eberhardt, Parnika Sharma, Niccolò Bruciaferri, Matthew Holcomb, Manuel A. Llanos, Althea Hansel-Harris, Allison Pearl Barkdull, Andreas Frank Tillack, Giulia Bianco, May-Linn Paulsen, Joani Mato, Ishan Taneja, and Stefano Forli
Journal of Chemical Information and Modeling 2025 65 (24), 13045-13050
DOI: 10.1021/acs.jcim.5c02271

Bakan A, Meireles LM, Bahar I.
ProDy: Protein Dynamics Inferred from Theory and Experiments.
Bioinformatics 2011 27(11):1575-1577. 
Bakan A, Dutta A, Mao W, Liu Y, Chennubhotla C, Lezon TR, Bahar I.
Evol and ProDy for Bridging Protein Sequence Evolution and Structural Dynamics.
Bioinformatics 2014 30(18):2681-2683.
Zhang S, Krieger JM, Zhang Y, Kaya C, Kaynak B, Mikulska-Ruminska K, Doruker P, Li H, Bahar I.
ProDy 2.0: Increased Scale and Scope after 10 Years of Protein Dynamics Modelling with Python.
Bioinformatics 2021 37(20):3657-3659.
"""

def obtain_map(pdbqt_file):
    premap = []
    with open(pdbqt_file, 'r') as f:
        for line in f:
            if line.startswith("REMARK INDEX MAP"):
                premap.extend(line.split()[3:])
    return premap

def main():
    parser = argparse.ArgumentParser(description="Mapping function")
    parser.add_argument("--map_pdbqt", required=True)
    parser.add_argument("--vina_pdb", required=True)
    parser.add_argument("--parms_pdb", required=True)
    parser.add_argument("-o", default="Mapped_pose")
    args = parser.parse_args()
    atom = parsePDB(args.vina_pdb)

    atompdb = parsePDB(args.parms_pdb)
    premap = obtain_map(args.map_pdbqt)
    
    mapping = {v: k for k, v in zip(premap[::2], premap[1::2])}

    new_coords = []
    new_names = []
    new_resnames = []

    for i in range(len(atom)):
        vina_idx = str(i + 1)
        
        if vina_idx in mapping:
            rosetta_idx = int(mapping[vina_idx]) - 1

            new_coords.append(atom[i].getCoords())
            new_names.append(atompdb[rosetta_idx].getName())
            new_resnames.append("LG1") 

    new_pdb = AtomGroup('Mapped_Ligand')
    new_pdb.setCoords(np.array(new_coords))
    new_pdb.setNames(new_names)
    new_pdb.setResnames(new_resnames)
    new_pdb.setOccupancies([1.0] * len(new_names))
    new_pdb.setResnums([1] * len(new_names))

    writePDB(args.o + ".pdb", new_pdb)

if __name__ == "__main__":
    main()