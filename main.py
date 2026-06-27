#!/usr/bin/env python
"""
ENERGY PREDICTION PIPELINE — Command-line interface
"""
import argparse
import logging
import sys
from pathlib import Path

# Allow running as  python main.py  from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline import Pipeline, PipelineConfig

def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="main.py",
        description="Energy Prediction Pipeline — OOP edition",
    )
    root.add_argument(
        "--base_dir", default=".",
        help="Project root directory (default: current directory)",
    )
    root.add_argument(
        "--steps_dir", default=None,
        help="Directory containing the original pipeline scripts",
    )
    root.add_argument(
        "--verbose", "-v", action="store_true",
        help="Enable DEBUG logging",
    )

    sub = root.add_subparsers(dest="command", required=True)

    p_lig = sub.add_parser("ligand", help="Ligand preparation")
    p_lig.add_argument("--name",   required=True)
    p_lig.add_argument("--smiles", required=True)
    p_lig.add_argument("--code",   required=True)

    p_enz = sub.add_parser("enzyme", help="Enzyme preparation")

    p_enz.add_argument("--code",     required=True)

    p_enz.add_argument("--pdb",      required=True)

    p_enz.add_argument("--chain",    default="A")
    p_enz.add_argument("--nstruct",  type=int, default=10)
    p_enz.add_argument("--cycles",   type=int, default=3)
    p_enz.add_argument("--n_workers_relax", type=int, default=2)

    p_doc = sub.add_parser("docking", help="Docking config + Vina")
    p_doc.add_argument("--code",      required=True)
    p_doc.add_argument("--ligand",    required=True)
    p_doc.add_argument("--center",    nargs=3, type=float)
    p_doc.add_argument("--box_size",  nargs=3, type=float, default=[20., 20., 20.])
    p_doc.add_argument("--exhaustiveness", type=int, default=8)
    p_doc.add_argument("--energy_range",   type=int, default=3)
    p_doc.add_argument("--n_poses",        type=int, default=9)
    p_doc.add_argument("--vina",      default="./vina")

    p_ene = sub.add_parser("energy", help="ΔG scoring")
    p_ene.add_argument("--code",       required=True)
    p_ene.add_argument("--ligand",     required=True)
    p_ene.add_argument("--index",      default="1")

    p_all = sub.add_parser("all", help="Full end-to-end pipeline")
    p_all.add_argument("--code",    required=True)
    p_all.add_argument("--ligand",  required=True)
    p_all.add_argument("--smiles",  required=True)
    p_all.add_argument("--pdb",     required=True)
    
    p_all.add_argument("--chain",   default="A")
    p_all.add_argument("--nstruct", type=int, default=10)
    p_all.add_argument("--cycles",  type=int, default=3)
    p_all.add_argument("--center",  nargs=3, type=float)
    p_all.add_argument("--box_size",nargs=3, type=float, default=[20., 20., 20.])
    p_all.add_argument("--exhaustiveness", type=int, default=8)
    p_all.add_argument("--energy_range",   type=int, default=3)
    p_all.add_argument("--n_poses",        type=int, default=9)
    p_all.add_argument("--index",   default="1")
    p_all.add_argument("--vina",    default="./vina")
    p_all.add_argument("--p2rank",  default="./p2rank_2.5/prank")
    p_all.add_argument("--n_workers_relax", type=int, default=2)
    
    p_mut = sub.add_parser("mutant", help="Mutant ΔΔG calculation")
    p_mut.add_argument("--wt_seqid",       required=True,  help="WT sequence ID (e.g. 379)")
    p_mut.add_argument("--mut_seqid",      required=True,  help="Mutant sequence ID")
    p_mut.add_argument("--mutation",       required=True,  help="Mutation code (e.g. A150L)")
    p_mut.add_argument("--ligand",         required=True,  help="Ligand name (e.g. BHET)")

    return root

def main() -> int:
    parser = build_parser()
    args   = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    base_dir  = Path(args.base_dir).resolve()
    steps_dir = Path(args.steps_dir) if args.steps_dir else base_dir / "Pipeline_steps"

    if args.command == "ligand":
        cfg = PipelineConfig(
            ligand_name = args.name,
            enzyme_code = args.code,
            smiles      = args.smiles,
            base_dir    = base_dir,
        )
        ok = Pipeline(cfg, steps_dir, log_level).run_ligand()

    elif args.command == "enzyme":
        cfg = PipelineConfig(
            enzyme_code     = args.code,
            chain_id        = args.chain,
            n_relax_structs = args.nstruct,
            relax_cycles    = args.cycles,
            base_dir        = base_dir,
        )
        ok = Pipeline(cfg, steps_dir, log_level).run_enzyme(raw_pdb=Path(args.pdb))

    elif args.command == "docking":
        cfg = PipelineConfig(
            enzyme_code    = args.code,
            ligand_name    = args.ligand,
            box_size       = tuple(args.box_size),
            exhaustiveness = args.exhaustiveness,
            energy_range   = args.energy_range,
            n_poses        = args.n_poses,
            vina_exe       = args.vina,
            base_dir       = base_dir,
        )
        center = tuple(args.center) if args.center else None
        ok = Pipeline(cfg, steps_dir, log_level).run_docking(center)

    elif args.command == "energy":
        cfg = PipelineConfig(
            enzyme_code   = args.code,
            ligand_name   = args.ligand,
            base_dir      = base_dir,
        )
        ok = Pipeline(cfg, steps_dir, log_level).run_energy(args.index)

    elif args.command == "all":
        cfg = PipelineConfig(
            ligand_name     = args.ligand,
            enzyme_code     = args.code,
            smiles          = args.smiles,
            chain_id        = args.chain,
            n_relax_structs = args.nstruct,
            relax_cycles    = args.cycles,
            box_size        = tuple(args.box_size),
            exhaustiveness  = args.exhaustiveness,
            energy_range    = args.energy_range,
            n_poses         = args.n_poses,
            vina_exe        = args.vina,
            p2rank_exe      = args.p2rank,
            base_dir        = base_dir,
            n_workers_relax = args.n_workers_relax,
        )
        center = tuple(args.center) if args.center else None
        ok = Pipeline(cfg, steps_dir, log_level).run_all(
            raw_pdb=Path(args.pdb),
            center=center,
            energy_index=args.index,
        )
    elif args.command == "mutant":
        cfg = PipelineConfig(
            enzyme_code     = args.wt_seqid, 
            wt_seqid        = args.wt_seqid,
            mut_seqid       = args.mut_seqid,
            mutation_code   = args.mutation,
            ligand_name     = args.ligand,
            base_dir        = base_dir,
        )
        ok = Pipeline(cfg, steps_dir, log_level).run_mutant()
    else:
        parser.print_help()
        return 1

    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())