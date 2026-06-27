import os
import sys
import argparse
import pathlib
import shutil
from multiprocessing import Pool

"""
ΔΔGFLOW Pipeline: Macromolecular FastRelax and Energy Minimization Module
Author: Maurizio Hernández Díaz (2026)

Description:
------------
This script orchestrates the structural relaxation and full-atom packing optimization
of clean protein receptors within the ΔΔGFLOW pipeline. It leverages PyRosetta's 
FastRelax protocol to perform iterative cycles of rotamer repacking and continuous 
conjugate-gradient energy minimization, effectively relieving steric clashes and 
optimizing hydrogen-bonding networks across the solvent-accessible surface.

To maximize throughput across large structural arrays, the script utilizes a 
multiprocessing pool worker setup, isolating PyRosetta initialization instances within 
independent CPU threads. The final structural outputs are evaluated using the standard 
ref2015 score function, generating an ordered thermodynamic hierarchy and isolating 
the lowest-energy conformer for subsequent docking parameterization.

Key functionalities include:
1. Isolated multiprocessing execution of packing routines to prevent thread deadlocks.
2. FastRelax cycle allocation linked to TaskFactory constraints (IncludeCurrent and RestrictToRepacking).
3. Full-atom scoring profile compilation via the score function (REF2015).
4. Tabular score file accumulation and sorting of independent structural configurations.
5. Extraction and deployment of the absolute lowest-energy baseline model (*_BEST.pdb).

Inputs:
-------
* Structural Template (--input / -s): Cleaned un-relaxed protein model in PDB format.
* Target Code Identifier (--code / -c): Unique reference tag identifying the target family tree.
* Optimization Scale: Structural sampling counts (--nstruct) and minimization cycles (--cycles).

Outputs:
--------
* Trajectory Score Profile ({relax_root}/scores/*_scores.sc): Tabular Rosetta score breakdown.
* Optimized Target Conformers ({relax_root}/*_relax_XXXX.pdb): Minimized output geometries.
* Absolute Energy Baseline ({relax_root}/Best_Model/*_BEST.pdb): Chosen structure for docking.
"""

def relax_worker(args):
    input_pdb, idx, cycles, file_stem, relax_root = args

    import pyrosetta
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.core.pack.task import TaskFactory
    from pyrosetta.rosetta.core.pack.task.operation import IncludeCurrent, RestrictToRepacking

    pyrosetta.init("-ex1 -ex2 -use_input_sc -flip_HNQ -no_optH false -mute all")

    pose = pyrosetta.pose_from_pdb(input_pdb)
    sfxn = pyrosetta.get_score_function()

    tf = TaskFactory()
    tf.push_back(IncludeCurrent())
    tf.push_back(RestrictToRepacking())

    relax = FastRelax(sfxn, cycles)
    relax.set_task_factory(tf)

    wp = pyrosetta.Pose()
    wp.assign(pose)
    relax.apply(wp)

    model_name = f"{file_stem}_relax_{idx:04d}.pdb"
    model_path = pathlib.Path(relax_root) / model_name
    wp.dump_pdb(str(model_path))
    energy = sfxn(wp)

    print(f"    -> {model_name} | Score: {energy:.3f}")
    return energy, str(model_path)


def main():
    parser = argparse.ArgumentParser(description="ENERGY PREDICTION PIPELINE - Step 3-Enzyme Relaxation protocol")
    parser.add_argument("--input",    "-s",  type=str, required=True, help="Clean PDB")
    parser.add_argument("--nstruct",  "-ns", type=int, default=10,    help="Nº of models (default: 10)")
    parser.add_argument("--cycles",   "-cs", type=int, default=3,     help="Relax cycles (default: 3)")
    parser.add_argument("--code",     "-c",  type=str, required=True,  help="Enzyme PDB code (ex:1CUS.pdb)")
    parser.add_argument("--n_workers","-nw", type=int, default=2,     help="Parallel relax workers (default: 2)")
    args = parser.parse_args()

    input_dir    = pathlib.Path("../Input_files")
    project_name = pathlib.Path(args.code).stem
    relax_root   = input_dir / f"{project_name}_cleaned" / f"Relax_results_{project_name}"
    score_dir    = relax_root / "scores"
    best_dir     = relax_root / "Best_Model"

    for d in [input_dir, relax_root, score_dir, best_dir]:
        d.mkdir(parents=True, exist_ok=True)

    if not os.path.exists(args.input):
        print(f"[-] ERROR:{args.input} is not within the current directory.")
        sys.exit(1)

    file_stem      = pathlib.Path(args.input).stem
    score_filename = score_dir / f"{file_stem}_scores.sc"

    worker_args = [
        (args.input, i, args.cycles, file_stem, str(relax_root))
        for i in range(1, args.nstruct + 1)
    ]

    with Pool(processes=args.n_workers) as pool:
        results = pool.map(relax_worker, worker_args)

    with open(score_filename, "w") as f_score:
        f_score.write("SCORE: total_score description \n")
        for energy, model_path in results:
            f_score.write(f"SCORE: {energy:12.3f}    {pathlib.Path(model_path).name}\n")

    results.sort(key=lambda x: x[0])
    best_score, best_path = results[0]

    final_destination = best_dir / f"{file_stem}_BEST.pdb"
    shutil.copy(best_path, final_destination)

    print("\n" + "="*50)
    print(f"Best_model {best_dir}/")
    print(f"Energies: {best_score:.3f}")
    print("="*50)


if __name__ == "__main__":
    main()
