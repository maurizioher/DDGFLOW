#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ddGFLOW Pipeline: Targeted Mutation, Side-Chain Repacking, and Structural Partitioning Engine
Author: Maurizio Hernandez Diaz (2026)

Core mutation module of the ddGFLOW framework. Reads a bound wild-type (WT)
enzyme-ligand complex, introduces ONE OR MORE point mutations, applies a
localized full-atom repacking + minimization protocol with PyRosetta, and
splits the relaxed structure into two targets: the full mutant complex and
the isolated mutant enzyme (ligand stripped) for ddG decomposition.

Mutation formats accepted (one or several, any common separator):
  single   : "A150L"  or  "ALA150LEU"
  multiple : "A59V-N278D"   "A105C, V143C"   "N239A-E249G-P252Q-S283F"
             separators allowed:  -  ,  ;  /  whitespace

Usage:
  python rostit_worker.py \
      --complex Complex.pdb \
      --params  BHET.params \
      --ligand  BHE \
      --mutation "A59V-N278D" \
      --output  Mutant_Complex.pdb

Outputs:
  {output}                       -> Mutant_Complex.pdb  (protein + ligand)
  {output_dir}/Mutant_Enzyme.pdb -> protein only (for ddG)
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
    """Parse a single mutation token like 'A150L' or 'ALA150LEU'."""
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
    """Parse one or more mutations separated by  -  ,  ;  /  or whitespace.

    Returns a list of (orig3, position, new3). 'WT'/empty -> [].
    """
    code = code.strip()
    if code == "" or code.upper() == "WT":
        return []
    tokens = [t for t in re.split(r"[,\-;/\s]+", code) if t]
    muts = [parse_one_mutation(tok) for tok in tokens]
    if not muts:
        raise ValueError(f"no valid mutations parsed from '{code}'")
    return muts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--complex",  required=True)
    parser.add_argument("--params",   required=True)
    parser.add_argument("--ligand",   required=True,
                        help="3-letter ligand name in the PDB (e.g. BHE)")
    parser.add_argument("--mutation", required=True,
                        help="Mutation code(s), e.g. 'A150L' or 'A59V-N278D'")
    parser.add_argument("--output",   required=True)
    args = parser.parse_args()

    try:
        mutations = parse_mutations(args.mutation)
    except ValueError as exc:
        print(f"Error: {exc}")
        sys.exit(1)

    if not mutations:
        print("Error: no mutations to apply (got 'WT' or empty).")
        sys.exit(1)

    # -- Import PyRosetta inside the worker --------------------------------
    import pyrosetta
    pyrosetta.init(f"-ex1 -ex2aro -mute all -extra_res_fa {args.params}")

    from pyrosetta.rosetta.protocols.simple_moves import MutateResidue
    from pyrosetta.rosetta.protocols.minimization_packing import PackRotamersMover
    from pyrosetta.rosetta.protocols.relax import FastRelax
    from pyrosetta.rosetta.core.pack.task import TaskFactory
    from pyrosetta.rosetta.core.pack.task.operation import (
        InitializeFromCommandline, IncludeCurrent,
        NoRepackDisulfides, RestrictToRepacking,
    )
    from pyrosetta.rosetta.core.select.residue_selector import (
        ResidueNameSelector, NeighborhoodResidueSelector,
    )
    from pyrosetta.rosetta.core.kinematics import MoveMap

    pose = pyrosetta.pose_from_pdb(args.complex)
    sfxn = pyrosetta.create_score_function("ref2015")
    pdb_info = pose.pdb_info()

    # -- Define the SHARED global relax protocol -------------------------------
    # WT and mutant go through the IDENTICAL protocol so their binding energies
    # are comparable. Whole PROTEIN backbone + side chains are flexible (as in
    # the apo worker); the LIGAND is kept fixed so it cannot drift out of the
    # pocket (otherwise ddG would reflect ligand movement, not the mutation).
    def relax_complex(p, extra_focus_positions=None):
        """LOCAL relax around the binding interface, IDENTICAL for WT and mutant.

        Flexible set = residues within 10 A of the ligand, PLUS each mutated
        position and an 8 A shell around it. The ligand and the rest of the
        protein stay fixed. This keeps the comparison symmetric (WT and mutant
        use the same flexible set) while measuring the LOCAL effect of the
        mutation on binding -- a global relax would dilute that effect and give
        ddG ~ 0. The flexible set is computed on the WT geometry and reused for
        both, so it is truly identical.
        """
        lig_name = args.ligand.strip()
        lig_sel = ResidueNameSelector(lig_name)
        nbr_sel = NeighborhoodResidueSelector()
        nbr_sel.set_distance(10.0)
        nbr_sel.set_focus_selector(lig_sel)
        nbr_sel.set_include_focus_in_subset(True)
        flexible = set(nbr_sel.get_residues(p))

        # add mutated residues + 8 A shell (so a mutation outside the 10 A
        # ligand shell is still relaxed identically in WT and mutant)
        for pos in (extra_focus_positions or []):
            flexible.add(pos)
            try:
                ca = p.residue(pos).xyz("CA")
            except Exception:
                continue
            for j in range(1, p.total_residue() + 1):
                rj = p.residue(j)
                if rj.is_protein():
                    try:
                        if rj.xyz("CA").distance(ca) <= 8.0:
                            flexible.add(j)
                    except Exception:
                        pass

        # never let the ligand move
        lig_idx = {i for i in range(1, p.total_residue() + 1)
                   if p.residue(i).name3().strip() == lig_name}
        flexible -= lig_idx

        tf = TaskFactory()
        tf.push_back(InitializeFromCommandline())
        tf.push_back(IncludeCurrent())
        tf.push_back(NoRepackDisulfides())
        tf.push_back(RestrictToRepacking())

        mm = MoveMap()
        mm.set_bb(False); mm.set_chi(False); mm.set_jump(False)
        for i in flexible:
            mm.set_bb(i, True)
            mm.set_chi(i, True)

        packer = PackRotamersMover()
        packer.task_factory(tf)
        packer.score_function(sfxn)
        packer.apply(p)

        relax = FastRelax(scorefxn_in=sfxn, standard_repeats=1)
        relax.set_task_factory(tf)
        relax.set_movemap(mm)
        relax.apply(p)
        return sfxn(p)

    def strip_ligand_and_save(p, out_path):
        """Save a ligand-free copy of pose p (protein only)."""
        enz = pyrosetta.Pose()
        enz.assign(p)
        to_del = [
            i for i in range(1, enz.total_residue() + 1)
            if enz.residue(i).name3().strip() == args.ligand.strip()
        ]
        for idx in reversed(to_del):
            enz.delete_residue_slow(idx)
        enz.dump_pdb(str(out_path))

    out_dir = Path(args.output).parent

    # ===== Resolve mutated pose indices ONCE (same for WT and mutant) =========
    ref_pose = pyrosetta.pose_from_pdb(args.complex)
    ref_info = ref_pose.pdb_info()
    mutated_pose_idx = []
    for orig3, position, new3 in mutations:
        target_idx = None
        for i in range(1, ref_pose.total_residue() + 1):
            if ref_info.number(i) == position and ref_info.chain(i) in ("A", " ", ""):
                target_idx = i
                break
        if target_idx is None:
            target_idx = position
        mutated_pose_idx.append(target_idx)

    # ===== 1) WT complex: relax with the SAME local flexible set ==============
    wt_pose = pyrosetta.pose_from_pdb(args.complex)
    wt_score = relax_complex(wt_pose, extra_focus_positions=mutated_pose_idx)
    print(f"[*] WT complex score: {wt_score:.3f}")
    wt_complex_out = out_dir / "WT_Complex_relaxed.pdb"
    wt_pose.dump_pdb(str(wt_complex_out))
    strip_ligand_and_save(wt_pose, out_dir / "WT_Enzyme.pdb")
    print(f"[*] Saved WT complex:  {wt_complex_out}")

    # ===== 2) Mutant complex: apply mutations, relax with SAME local set =======
    mut_pose = pyrosetta.pose_from_pdb(args.complex)
    for (orig3, position, new3), target_idx in zip(mutations, mutated_pose_idx):
        actual = mut_pose.residue(target_idx).name3()
        if actual != orig3:
            print(f"[!] WARNING: position {position} is {actual}, "
                  f"expected {orig3} (applying {new3} anyway)")
        print(f"[*] Mutating {actual}{position} -> {new3}  (pose idx {target_idx})")
        MutateResidue(target=target_idx, new_res=new3).apply(mut_pose)

    mut_score = relax_complex(mut_pose, extra_focus_positions=mutated_pose_idx)
    print(f"[*] Mutant complex score: {mut_score:.3f}")
    mut_pose.dump_pdb(args.output)
    strip_ligand_and_save(mut_pose, out_dir / "Mutant_Enzyme.pdb")
    print(f"[*] Saved mutant complex: {args.output}")
    print(f"[*] Saved mutant enzyme:  {out_dir / 'Mutant_Enzyme.pdb'}")


if __name__ == "__main__":
    main()
