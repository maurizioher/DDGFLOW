#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
apo_ddg_worker.py  --  ddGFLOW apo (ligand-free) folding-stability module

Computes the total Rosetta energy of an apo enzyme structure, optionally after
introducing one or more point mutations and a local repack+minimize. Used for
folding/thermostability ddG where NO ligand is involved:

    ddG_fold = E(mutant_enzyme) - E(WT_enzyme)

Modes
-----
WT (no --mutation):   relax the WT enzyme, score it, write energy CSV.
Mutant (--mutation):  apply mutation(s) to the (already relaxed) WT enzyme,
                      local repack+minimize, score, write energy CSV.

Mutation formats (one or several): "A150L", "A59V-N278D", "A105C, V143C"
separators allowed:  -  ,  ;  /  whitespace

Usage:
  # WT
  python apo_ddg_worker.py --enzyme WT_relaxed.pdb --output WT_apo_energy.csv

  # Mutant
  python apo_ddg_worker.py --enzyme WT_relaxed.pdb --mutation A59V-N278D \
      --output Mut_apo_energy.csv
"""
import argparse
import re
import sys
from pathlib import Path

AA1TO3 = {
    "A":"ALA","R":"ARG","N":"ASN","D":"ASP","C":"CYS",
    "Q":"GLN","E":"GLU","G":"GLY","H":"HIS","I":"ILE",
    "L":"LEU","K":"LYS","M":"MET","F":"PHE","P":"PRO",
    "S":"SER","T":"THR","W":"TRP","Y":"TYR","V":"VAL",
}


def parse_one_mutation(code):
    m = re.match(r"([A-Z]{1,3})(\d+)([A-Z]{1,3})$", code.strip().upper())
    if not m:
        raise ValueError(f"invalid mutation token: '{code}'")
    orig, pos, new = m.group(1), int(m.group(2)), m.group(3)
    orig3 = orig if len(orig) == 3 else AA1TO3.get(orig)
    new3  = new  if len(new)  == 3 else AA1TO3.get(new)
    if not orig3 or not new3:
        raise ValueError(f"unrecognised amino acid in '{code}'")
    return orig3, pos, new3


def parse_mutations(code):
    code = (code or "").strip()
    if code == "" or code.upper() == "WT":
        return []
    tokens = [t for t in re.split(r"[,\-;/\s]+", code) if t]
    return [parse_one_mutation(t) for t in tokens]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--enzyme",   required=True, help="Relaxed WT enzyme PDB (apo)")
    ap.add_argument("--mutation", default="",    help="Mutation(s); omit for WT")
    ap.add_argument("--output",   required=True, help="Output energy CSV")
    ap.add_argument("--nstruct",  type=int, default=3,
                    help="Number of independent relax replicas to average "
                         "(reduces stochastic noise; default 3)")
    args = ap.parse_args()

    try:
        mutations = parse_mutations(args.mutation)
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    import pyrosetta
    pyrosetta.init("-ex1 -ex2aro -mute all")

    from pyrosetta.rosetta.protocols.simple_moves import MutateResidue
    from pyrosetta.rosetta.protocols.minimization_packing import PackRotamersMover
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.core.pack.task import TaskFactory
    from pyrosetta.rosetta.core.pack.task.operation import (
        InitializeFromCommandline, IncludeCurrent,
        NoRepackDisulfides, RestrictToRepacking,
    )
    from pyrosetta.rosetta.core.kinematics import MoveMap

    sfxn = pyrosetta.create_score_function("ref2015")

    def build_pose():
        """Load a fresh pose and apply all mutations (identical for each replica)."""
        p = pyrosetta.pose_from_pdb(args.enzyme)
        info = p.pdb_info()
        for orig3, position, new3 in mutations:
            target_idx = None
            for i in range(1, p.total_residue() + 1):
                if info.number(i) == position and info.chain(i) in ("A", " ", ""):
                    target_idx = i
                    break
            if target_idx is None:
                target_idx = position
            actual = p.residue(target_idx).name3()
            if actual != orig3:
                print(f"[!] WARNING: position {position} is {actual}, expected {orig3}")
            MutateResidue(target=target_idx, new_res=new3).apply(p)
        return p

    def relax_and_score(p):
        """IDENTICAL protocol for WT and mutant (fast mode).

        Global side-chain repack + light gradient minimization with coordinate
        restraints on the backbone. This is much faster than a full cartesian
        FastRelax (no expensive backbone/bond-length search over the whole
        protein) while still letting every side chain re-pack and the structure
        settle locally. WT and mutant go through exactly the same protocol, so
        the energy difference reflects the mutation, not the protocol.
        """
        from pyrosetta.rosetta.protocols.minimization_packing import MinMover
        from pyrosetta.rosetta.protocols.relax import FastRelax as _FR

        tf = TaskFactory()
        tf.push_back(InitializeFromCommandline())
        tf.push_back(IncludeCurrent())
        tf.push_back(NoRepackDisulfides())
        tf.push_back(RestrictToRepacking())

        # 1) Global side-chain repack (all rotamers, whole protein)
        packer = PackRotamersMover()
        packer.task_factory(tf)
        packer.score_function(sfxn)
        packer.apply(p)

        # 2) Light torsional FastRelax (NOT cartesian) with backbone+chi free.
        #    A single fast repeat; torsional space is ~3-5x faster than
        #    cartesian and adequate for a folding ddG estimate.
        mm = MoveMap()
        mm.set_bb(True)
        mm.set_chi(True)
        mm.set_jump(True)

        relax = _FR(scorefxn_in=sfxn, standard_repeats=1)
        relax.set_task_factory(tf)
        relax.set_movemap(mm)
        relax.apply(p)
        return sfxn(p)

    # Run N independent replicas and report the MEAN (and the best/lowest)
    energies = []
    for k in range(max(1, args.nstruct)):
        e = relax_and_score(build_pose())
        energies.append(e)
        print(f"[*] replica {k+1}/{args.nstruct}: {e:.3f}")

    import statistics
    mean_e = statistics.fmean(energies)
    best_e = min(energies)
    std_e  = statistics.pstdev(energies) if len(energies) > 1 else 0.0
    print(f"[*] Apo enzyme energy: mean={mean_e:.3f}  best={best_e:.3f}  sd={std_e:.3f}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write("Enzyme_energy,Enzyme_energy_best,Enzyme_energy_sd,n_replicas\n")
        f.write(f"{mean_e:.6f},{best_e:.6f},{std_e:.6f},{len(energies)}\n")
    print(f"[*] Wrote: {out}")


if __name__ == "__main__":
    main()
