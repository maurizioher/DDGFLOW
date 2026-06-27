import argparse
import pathlib
import pandas as pd
import pyrosetta
import sys
from pyrosetta.rosetta.protocols.minimization_packing import MinMover
"""
ΔΔGFLOW pipeline, 2026.
Author: Maurizio Hernández Díaz.

Description:
------------
This script utilizes PyRosetta dependencies to calculate the 
total full-atom thermodynamic score (Gibbs free energy approximation or ΔΔG) of bound complexes,
isolated enzymes, and free ligand conformations. 

The protocol carries out a constrained energy minimization protocol (relaxing side-chain
chi angles while keeping the protein backbone fixed).
It subsequently evaluates the net binding affinity using a 
thermodynamic subtraction model: ΔG = E(Complex) - E(Enzyme) - E(Ligand).

Key functionalities include:
1. Side-chain conformation optimization via MoveMap and MinMover.
2. External topology integration via custom ligand parameter files (.params).
3. Thread-safe initialization and execution of the full-atom score function (REF2015).
4. Automated accumulation, sorting, and export of multi-pose affinity reports.

Inputs:
-------
* Structural components: Bound complex (--Complex), mapped ligand (--Mapped_ligand), 
and clean enzyme (--Enzyme) in standard PDB format.
* Chemical Topology: Forcefield parameters for custom non-polymeric residues (--Params).

Outputs:
--------
Report (*.csv) detailing raw full-atom internal energies and decoupled net affinity scores (dG) sorted by predicted stability.

CITATION:
--------
Leaver-Fay A, Tyka M, Lewis SM, Lange OF, Thompson J, Jacak R, Kaufman K, Renfrew PD, Smith CA, Sheffler W, Davis IW, Cooper S, Treuille A, Mandell DJ, Richter F, Ban YE, Fleishman SJ, Corn JE, Kim DE, Lyskov S, Berrondo M, Mentzer S, Popović Z, Havranek JJ, Karanicolas J, Das R, Meiler J, Kortemme T, Gray JJ, Kuhlman B, Baker D, Bradley P. ROSETTA3: an object-oriented software suite for the simulation and design of macromolecules. Methods Enzymol. 2011;487:545-74. doi: 10.1016/B978-0-12-381270-4.00019-6.

"""


def energies_calculation(pdb_file, scorefxn):
    pdb_path = pathlib.Path(pdb_file).resolve()
    if not pdb_path.exists():
        raise FileNotFoundError(f"PDB file not found: {pdb_path}")

    pose = pyrosetta.pose_from_pdb(str(pdb_path))
    
    movemap = pyrosetta.MoveMap()
    movemap.set_chi(True)
    movemap.set_bb(False)
    
    min_mover = MinMover(movemap, scorefxn, "lbfgs_armijo_nonmonotone", 0.01, True)
    min_mover.deriv_check(False)
    min_mover.apply(pose)
    
    return scorefxn(pose)

def main():
    parser = argparse.ArgumentParser(description="ENERGY PREDICTION PIPELINE")
    parser.add_argument("--Complex", "-c", type=str, required=True)
    parser.add_argument("--Mapped_ligand", "-l", type=str, required=True)
    parser.add_argument("--Enzyme", "-e", type=str, required=True)
    parser.add_argument("--Params", "-p", type=str, required=True)
    parser.add_argument("--pose_name", type=str, required=False)
    parser.add_argument("--out_csv", type=str, required=False,
                        help="Explicit output CSV path. "
                             "If omitted, falls back to ../DG_{enzyme_stem}.csv")
    
    args = parser.parse_args()
    
    pyrosetta.init(f"-ex1 -ex2aro -mute all -extra_res_fa {args.Params}")
    scorefxn = pyrosetta.get_fa_scorefxn()

    pose_label = args.pose_name if args.pose_name else pathlib.Path(".").resolve().name
    results = {'pose': pose_label}
    
    targets = {
        "Complex": args.Complex,
        "Ligand": args.Mapped_ligand,
        "Enzyme": args.Enzyme
    }

    try:
        for name, pdb_path in targets.items():
            results[f'{name}_energy'] = energies_calculation(pdb_path, scorefxn)
            
        results['dG'] = results['Complex_energy'] - results['Enzyme_energy'] - results['Ligand_energy']
        
    except Exception as e:
        print(f"ERROR processing {pose_label}: {e}")
        sys.exit(1)

    df = pd.DataFrame([results])

    # ── Determine output path ────────────────────────────────────────────
    if args.out_csv:
        output_path = pathlib.Path(args.out_csv)
    else:
        # Legacy fallback: write to parent dir of CWD
        enzyme_stem = pathlib.Path(args.Enzyme).stem
        output_path = pathlib.Path("..") / f"DG_{enzyme_stem}.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Append to existing file if present (multiple poses write to same CSV)
    if output_path.exists():
        df_existing = pd.read_csv(output_path)
        df = pd.concat([df_existing, df], ignore_index=True)

    df = df.sort_values("dG").reset_index(drop=True)
    df.to_csv(output_path, index=False)

    print(f"DONE: {pose_label} score saved to {output_path}")

if __name__ == "__main__":
    main()
