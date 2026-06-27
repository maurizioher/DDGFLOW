"""
run_batch.py  —  Batch orchestrator for the Energy Prediction Pipeline
Author: Maurizio Hernández Díaz

Usage examples
--------------
# Full batch:
python run_batch.py \
    --csv      /data/dataset.csv \
    --pdbs     /data/Predicted_pdbs_wt \
    --base_dir /data/pipeline_run

# Single WT for testing:
python run_batch.py \
    --csv        /data/dataset.csv \
    --pdbs       /data/Predicted_pdbs_wt \
    --base_dir   /data/pipeline_run \
    --wt_filter  SEQ00296419

# Only mutants (WTs already computed):
python run_batch.py ... --only_mutants

# Only WT phase:
python run_batch.py ... --only_wt
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from tqdm import tqdm


# ─── Logging ─────────────────────────────────────────────────────────────────

def setup_logger(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger("Orchestrator")


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _clean_ligand_name(raw: str) -> str:
    return raw.strip().replace(" ", "_").replace("(", "").replace(")", "")


def _safe_read_csv(path):
    """Read a CSV tolerating macOS AppleDouble / corrupt bytes.

    Returns a DataFrame, or None if the file is unreadable/empty (so the
    caller can recompute instead of crashing the whole batch).
    """
    from pathlib import Path as _P
    p = _P(path)
    if not p.exists() or p.stat().st_size == 0 or p.name.startswith("._"):
        return None
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(p, encoding=enc)
            return df if not df.empty else None
        except (UnicodeDecodeError, pd.errors.ParserError,
                pd.errors.EmptyDataError):
            continue
        except Exception:
            return None
    return None


def _run(cmd: list[str], logger: logging.Logger, cwd=None) -> bool:
    try:
        subprocess.run([str(c) for c in cmd], check=True, cwd=cwd)
        return True
    except subprocess.CalledProcessError as exc:
        logger.error(
            "Command failed (exit %d): %s",
            exc.returncode,
            " ".join(str(c) for c in cmd),
        )
        return False


# ─── WT processing ────────────────────────────────────────────────────────────

def _best_model_path(base_dir: Path, seq_id: str) -> Path:
    """Canonical location of the relaxed WT best model (from config.py)."""
    return (base_dir / "Input_files" / f"{seq_id}_cleaned"
            / f"Relax_results_{seq_id}" / "Best_Model"
            / f"{seq_id}_cleaned_BEST.pdb")


def _ensure_wt_relaxed(seq_id: str, args, logger) -> Path | None:
    """Make sure the WT enzyme is cleaned+relaxed; return best_model path.

    Reuses `main.py enzyme`, whose relax step is cached, so repeated calls for
    the same seqid are cheap.
    """
    base_dir = Path(args.base_dir)
    best = _best_model_path(base_dir, seq_id)
    if best.exists():
        return best

    # Locate + stage the raw PDB
    input_dir = base_dir / "Input_files"
    input_dir.mkdir(parents=True, exist_ok=True)
    target_pdb = input_dir / f"{seq_id}.pdb"
    candidates = [
        Path(args.pdbs) / seq_id / f"{seq_id}_model_0.pdb",
        Path(args.pdbs) / seq_id / f"{seq_id}.pdb",
    ]
    source_pdb = next((c for c in candidates if c.exists()), None)
    if source_pdb is None:
        matches = sorted(Path(args.pdbs).rglob(f"{seq_id}*.pdb"))
        matches = [m for m in matches if "model_0" in m.name or m.stem == seq_id]
        source_pdb = matches[0] if matches else None
    if source_pdb is None:
        logger.warning("[APO] PDB not found for %s — skipping.", seq_id)
        return None
    shutil.copy(source_pdb, target_pdb)

    cmd = [
        "python", "main.py", "enzyme",
        "--code", seq_id,
        "--pdb",  str(target_pdb),
        "--chain", args.chain,
        "--nstruct",       str(args.nstruct),
        "--cycles",        str(args.cycles),
        "--n_workers_relax", str(args.n_workers_relax),
    ]
    if args.verbose:
        cmd.append("-v")
    logger.info("[APO] Relaxing WT enzyme %s", seq_id)
    if not _run(cmd, logger, cwd=base_dir):
        return None
    return best if best.exists() else None


def process_wt_apo(row, args, logger) -> dict | None:
    """Apo (ligand-free) WT: relax enzyme, score total energy."""
    seq_id = str(row["WT_SEQID"])
    base_dir    = Path(args.base_dir)
    results_dir = base_dir / "Outputs" / f"{seq_id}_apo_results"
    e_csv       = results_dir / f"APO_{seq_id}.csv"

    if e_csv.exists():
        _df = _safe_read_csv(e_csv)
        if _df is not None:
            logger.info("[APO-WT] Reusing existing energy for %s", seq_id)
            return {"wt_seqid": seq_id, "dG_WT": float(_df.iloc[0]["Enzyme_energy"])}
        logger.warning("[APO-WT] %s energy CSV unreadable — recomputing.", seq_id)

    best = _ensure_wt_relaxed(seq_id, args, logger)
    if best is None:
        return None

    results_dir.mkdir(parents=True, exist_ok=True)
    worker = base_dir / "Pipeline_steps" / "apo_ddg_worker.py"
    py = sys.executable
    cmd = [py, str(worker), "--enzyme", str(best), "--output", str(e_csv),
           "--nstruct", str(args.nstruct)]
    logger.info("[APO-WT] Scoring WT enzyme %s", seq_id)
    if not _run(cmd, logger, cwd=base_dir):
        return None
    if not e_csv.exists():
        logger.error("[APO-WT] Energy CSV not produced for %s", seq_id)
        return None
    val = float(pd.read_csv(e_csv).iloc[0]["Enzyme_energy"])
    return {"wt_seqid": seq_id, "dG_WT": val}


def process_mutant_apo(row, wt_results, args, logger) -> dict | None:
    """Apo (ligand-free) mutant: ddG_fold = E(mut_enzyme) - E(WT_enzyme)."""
    wt_seqid  = str(row["WT_SEQID"])
    mut_seqid = str(row["MUT_SEQID"])
    mutation  = str(row.get("SUBSTITUTION", row.get("mutation", ""))).strip()

    base_dir    = Path(args.base_dir)
    results_dir = base_dir / "Outputs" / f"{wt_seqid}_apo_results"
    ddg_csv     = results_dir / f"DDG_apo_{mutation}.csv"

    # WT energy (compute on the fly if missing)
    if wt_seqid not in wt_results:
        wt_res = process_wt_apo(row, args, logger)
        if not wt_res:
            logger.warning("[APO-MUT] No WT for %s — skipping %s.", wt_seqid, mutation)
            return None
        wt_results[wt_seqid] = wt_res
    dg_wt = wt_results[wt_seqid]["dG_WT"]

    if ddg_csv.exists():
        _df = _safe_read_csv(ddg_csv)
        if _df is not None:
            logger.info("[APO-MUT] Reusing %s / %s", wt_seqid, mutation)
            r = _df.iloc[0].to_dict()
            return {"wt_seqid": wt_seqid, "ligand": "apo", "dG_WT": dg_wt,
                    "mutation": mutation, "mut_seqid": mut_seqid,
                    "dG_Mutant": float(r["dG_Mutant"]), "ddG": float(r["ddG"])}
        logger.warning("[APO-MUT] %s/%s DDG CSV unreadable — recomputing.",
                       wt_seqid, mutation)

    best = _best_model_path(base_dir, wt_seqid)
    if not best.exists():
        if _ensure_wt_relaxed(wt_seqid, args, logger) is None:
            return None

    results_dir.mkdir(parents=True, exist_ok=True)
    mut_e_csv = results_dir / f"mut_energy_{mutation}.csv"
    worker = base_dir / "Pipeline_steps" / "apo_ddg_worker.py"
    py = sys.executable
    cmd = [py, str(worker), "--enzyme", str(best),
           "--mutation", mutation, "--output", str(mut_e_csv),
           "--nstruct", str(args.nstruct)]
    logger.info("[APO-MUT] Scoring mutant %s / %s", wt_seqid, mutation)
    if not _run(cmd, logger, cwd=base_dir):
        return None
    if not mut_e_csv.exists():
        logger.error("[APO-MUT] Mutant energy not produced for %s.", mutation)
        return None

    dg_mut = float(pd.read_csv(mut_e_csv).iloc[0]["Enzyme_energy"])
    ddg    = dg_mut - dg_wt
    pd.DataFrame([{
        "mutation": mutation, "wt_seqid": wt_seqid, "mut_seqid": mut_seqid,
        "dG_WT": dg_wt, "dG_Mutant": dg_mut, "ddG": ddg,
    }]).to_csv(ddg_csv, index=False)
    logger.info("[APO-MUT] %s  ddG_fold=%.2f", mutation, ddg)
    return {"wt_seqid": wt_seqid, "ligand": "apo", "dG_WT": dg_wt,
            "mutation": mutation, "mut_seqid": mut_seqid,
            "dG_Mutant": dg_mut, "ddG": ddg}


def process_wt(row: pd.Series, args: argparse.Namespace, logger: logging.Logger) -> dict | None:
    seq_id = str(row["WT_SEQID"])
    ligand = _clean_ligand_name(str(row["ligand_name"]))
    smiles = str(row["SMILES"])

    base_dir    = Path(args.base_dir)
    outputs_dir = base_dir / "Outputs"
    results_dir = outputs_dir / f"{seq_id}_{ligand}_results"
    dg_csv      = results_dir / f"DG_{seq_id}.csv"

    # Already done — reuse
    if dg_csv.exists():
        logger.info("[WT] Reusing existing results for %s / %s", seq_id, ligand)
        df   = pd.read_csv(dg_csv)
        best = df.sort_values("dG").iloc[0]
        return {"wt_seqid": seq_id, "ligand": ligand, "dG_WT": float(best["dG"])}

    # Copy PDB — structure is  {pdbs}/{seq_id}/{seq_id}_model_0.pdb
    # We keep the local copy named {seq_id}.pdb so the rest of the pipeline
    # (which derives everything from --code) works unchanged.
    input_dir  = base_dir / "Input_files"
    input_dir.mkdir(parents=True, exist_ok=True)
    target_pdb = input_dir / f"{seq_id}.pdb"

    # 1) Fast path: expected canonical locations
    candidates = [
        Path(args.pdbs) / seq_id / f"{seq_id}_model_0.pdb",
        Path(args.pdbs) / seq_id / f"{seq_id}.pdb",
    ]
    source_pdb = next((c for c in candidates if c.exists()), None)

    # 2) Fallback: recursive search for {seq_id}*.pdb (prefer WT model_0)
    if source_pdb is None:
        matches = sorted(Path(args.pdbs).rglob(f"{seq_id}*.pdb"))
        matches = [m for m in matches if "model_0" in m.name or m.stem == seq_id]
        if matches:
            source_pdb = matches[0]

    if source_pdb is None:
        logger.warning("[WT] PDB not found for %s under %s — skipping.", seq_id, args.pdbs)
        return None

    shutil.copy(source_pdb, target_pdb)

    cmd = [
        "python", "main.py", "all",
        "--code",    seq_id,
        "--ligand",  ligand,
        "--smiles",  smiles,
        "--pdb",     str(target_pdb),
        "--chain",   args.chain,
        "--nstruct",         str(args.nstruct),
        "--cycles",          str(args.cycles),
        "--n_workers_relax", str(args.n_workers_relax),
        "--exhaustiveness",  str(args.exhaustiveness),
        "--energy_range",    str(args.energy_range),
        "--n_poses",         str(args.n_poses),
        "--vina",            str(args.vina),
        "--p2rank",          str(args.p2rank),
        "--box_size",
            str(args.box_size[0]),
            str(args.box_size[1]),
            str(args.box_size[2]),
    ]
    if args.verbose:
        cmd.append("-v")

    logger.info("[WT] Running pipeline for %s / %s", seq_id, ligand)
    if not _run(cmd, logger, cwd=base_dir):
        return None

    if not dg_csv.exists():
        logger.error("[WT] Expected CSV not found after run: %s", dg_csv)
        return None

    df   = pd.read_csv(dg_csv)
    best = df.sort_values("dG").iloc[0]
    return {"wt_seqid": seq_id, "ligand": ligand, "dG_WT": float(best["dG"])}


# ─── Mutant processing ────────────────────────────────────────────────────────

def process_mutant(
    row: pd.Series,
    wt_results: dict[str, dict],
    args: argparse.Namespace,
    logger: logging.Logger,
) -> dict | None:
    wt_seqid  = str(row["WT_SEQID"])
    mut_seqid = str(row["MUT_SEQID"])
    # Mutation column is "SUBSTITUTION" in this dataset (fallback to "mutation")
    mutation  = str(row.get("SUBSTITUTION", row.get("mutation", ""))).strip()
    # The mutant has ITS OWN ligand in the CSV — do NOT inherit the WT's.
    ligand    = _clean_ligand_name(str(row["ligand_name"]))

    # WT results are keyed by (wt_seqid, ligand): the same enzyme can be
    # evaluated against several ligands, each with its own WT complex / dG.
    wt_key = (wt_seqid, ligand)

    base_dir    = Path(args.base_dir)
    outputs_dir = base_dir / "Outputs"
    results_dir = outputs_dir / f"{wt_seqid}_{ligand}_results"
    dg_csv_wt   = results_dir / f"DG_{wt_seqid}.csv"

    if wt_key not in wt_results:
        # The mutant references a (seqid, ligand) WT that was never run as an
        # explicit WT row (common: the dataset only lists the WT-ligand pair
        # under the mutant rows). The WT complex depends only on seqid+ligand,
        # not on the mutation, so we can compute it on the fly.
        if dg_csv_wt.exists():
            # WT was computed in a previous session — load it.
            best = pd.read_csv(dg_csv_wt).sort_values("dG").iloc[0]
            wt_results[wt_key] = {"wt_seqid": wt_seqid, "ligand": ligand,
                                  "dG_WT": float(best["dG"])}
        else:
            logger.info("[MUT] WT for %s / %s not found — computing it on the fly "
                        "(needed by mutant %s).", wt_seqid, ligand, mutation)
            # Build a synthetic WT row from the mutant's own fields
            wt_row = row.copy()
            wt_row["MUT_SEQID"] = ""
            wt_result = process_wt(wt_row, args, logger)
            if not wt_result:
                logger.warning("[MUT] Could not build WT for %s / %s — skipping "
                               "mutant %s.", wt_seqid, ligand, mutation)
                return None
            wt_results[wt_key] = wt_result

    wt_info = wt_results[wt_key]
    dg_wt   = wt_info["dG_WT"]

    mutant_dir  = results_dir / f"mutant_{mutation}"
    ddg_csv     = mutant_dir / f"DDG_{mutation}.csv"

    # Already done — reuse
    if ddg_csv.exists():
        logger.info("[MUT] Reusing existing results for %s / %s", wt_seqid, mutation)
        row_data = pd.read_csv(ddg_csv).iloc[0].to_dict()
        return _build_mutant_result(row_data, wt_seqid, ligand, dg_wt)

    if not dg_csv_wt.exists():
        logger.warning("[MUT] WT CSV missing for %s — skipping mutant %s.", wt_seqid, mutation)
        return None

    cmd = [
        "python", "main.py", "mutant",
        "--wt_seqid",      wt_seqid,
        "--mut_seqid",     mut_seqid,
        "--mutation",      mutation,
        "--ligand",        ligand,
    ]
    if args.verbose:
        cmd.append("-v")

    logger.info("[MUT] Running mutant pipeline for %s / %s / %s", wt_seqid, ligand, mutation)
    if not _run(cmd, logger, cwd=base_dir):
        return None

    if not ddg_csv.exists():
        logger.error("[MUT] Expected DDG CSV not found: %s", ddg_csv)
        return None

    row_data = pd.read_csv(ddg_csv).iloc[0].to_dict()
    return _build_mutant_result(row_data, wt_seqid, ligand, dg_wt)


def _build_mutant_result(row_data: dict, wt_seqid: str, ligand: str, dg_wt: float) -> dict:
    dg_mut = float(row_data.get("dG_Mutant", row_data.get("dG", float("nan"))))
    ddg    = float(row_data.get("ddG", dg_mut - dg_wt))
    return {
        "wt_seqid":  wt_seqid,
        "ligand":    ligand,
        "dG_WT":     dg_wt,
        "mutation":  row_data.get("mutation", ""),
        "mut_seqid": row_data.get("mut_seqid", ""),
        "dG_Mutant": dg_mut,
        "ddG":       ddg,
    }


# ─── CLI ─────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_batch.py",
        description="Batch Energy Prediction Orchestrator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Required
    req = p.add_argument_group("Required")
    req.add_argument("--csv",      required=True, metavar="FILE",
                     help="Input CSV (WT_SEQID, ligand_name, SMILES [, MUT_SEQID, mutation])")
    req.add_argument("--pdbs",     required=True, metavar="DIR",
                     help="Directory containing {SEQ_ID}.pdb predicted structures")
    req.add_argument("--base_dir", required=True, metavar="DIR",
                     help="Project root — Input_files/ and Outputs/ created here")

    # Output
    out = p.add_argument_group("Output")
    out.add_argument("--report", default=None, metavar="FILE",
                     help="Final CSV report (default: base_dir/FINAL_ORCHESTRATED_RESULTS.csv)")
    out.add_argument("--log",    default=None, metavar="FILE",
                     help="Log file (default: base_dir/orchestrator.log)")

    # Parallelism
    par = p.add_argument_group("Parallelism")
    par.add_argument("--n_workers_batch", type=int, default=1,  metavar="N",
                     help="Parallel pipeline jobs")
    par.add_argument("--n_workers_relax", type=int, default=4,  metavar="N",
                     help="Parallel relax workers per WT job")

    # Run control
    ctl = p.add_argument_group("Run control")
    ctl.add_argument("--wt_filter",    default=None, metavar="SEQ1,SEQ2",
                     help="Process only these WT_SEQIDs (comma-separated)")
    ctl.add_argument("--max_len",      type=int, default=700, metavar="N",
                     help="Skip entries whose SEQUENCE_LENGTH exceeds N "
                          "(default 700; use 0 to disable the length filter)")
    ctl.add_argument("--apo",          action="store_true",
                     help="Force apo/folding ddG mode (no ligand): "
                          "ddG = E(mutant_enzyme) - E(WT_enzyme). "
                          "Auto-enabled when the CSV has no ligand columns.")
    ctl.add_argument("--only_wt",      action="store_true",
                     help="Run only WT phase, skip mutants")
    ctl.add_argument("--only_mutants", action="store_true",
                     help="Run only mutant phase (WTs must already exist)")
    ctl.add_argument("--resume",       action="store_true",
                     help="Explicit resume flag (skipping already-done entries is always the default)")

    # Conda envs

    # Pipeline parameters
    pip = p.add_argument_group("Pipeline parameters")
    pip.add_argument("--chain",          default="A",             metavar="ID")
    pip.add_argument("--nstruct",        type=int,   default=10,  metavar="N")
    pip.add_argument("--cycles",         type=int,   default=3,   metavar="N")
    pip.add_argument("--exhaustiveness", type=int,   default=8,   metavar="N")
    pip.add_argument("--energy_range",   type=int,   default=3,   metavar="N")
    pip.add_argument("--n_poses",        type=int,   default=9,   metavar="N")
    pip.add_argument("--box_size", nargs=3, type=float,
                     default=[20., 20., 20.], metavar=("X", "Y", "Z"))

    # External tools
    ext = p.add_argument_group("External executables")
    ext.add_argument("--vina",      default="./vina",             metavar="PATH")
    ext.add_argument("--p2rank",    default="./p2rank_2.5/prank", metavar="PATH")
    ext.add_argument("--steps_dir", default=None,                 metavar="DIR",
                     help="Pipeline_steps/ dir (default: base_dir/Pipeline_steps)")

    p.add_argument("-v", "--verbose", action="store_true",
                   help="Pass -v to each main.py call")

    return p


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = build_parser()
    args   = parser.parse_args()

    base_dir = Path(args.base_dir).resolve()

    report_path = (
        Path(args.report).resolve() if args.report
        else base_dir / "FINAL_ORCHESTRATED_RESULTS.csv"
    )
    log_path = (
        Path(args.log).resolve() if args.log
        else base_dir / "orchestrator.log"
    )

    logger = setup_logger(log_path)
    logger.info("=" * 60)
    logger.info("  BATCH ORCHESTRATOR")
    logger.info("  CSV      : %s", args.csv)
    logger.info("  PDBs     : %s", args.pdbs)
    logger.info("  Base dir : %s", base_dir)
    logger.info("  Report   : %s", report_path)
    logger.info("  Workers  : batch=%d  relax=%d", args.n_workers_batch, args.n_workers_relax)
    logger.info("=" * 60)

    # Load CSV
    df = pd.read_csv(args.csv)

    # Detect mode:
    #   binding mode  -> needs ligand_name + SMILES (ddG of binding)
    #   apo/folding   -> no ligand columns (ddG of folding stability)
    has_ligand = {"ligand_name", "SMILES"}.issubset(df.columns)
    apo_mode   = getattr(args, "apo", False) or not has_ligand

    if apo_mode:
        if "WT_SEQID" not in df.columns:
            logger.error("CSV is missing required column: WT_SEQID")
            return 1
        logger.info("MODE: apo / folding ddG (no ligand) -- "
                    "ddG = E(mutant_enzyme) - E(WT_enzyme)")
    else:
        missing = {"WT_SEQID", "ligand_name", "SMILES"} - set(df.columns)
        if missing:
            logger.error("CSV is missing required columns: %s", missing)
            return 1
        logger.info("MODE: binding ddG (ligand present)")

    # Filter
    if args.wt_filter:
        ids = [s.strip() for s in args.wt_filter.split(",")]
        df  = df[df["WT_SEQID"].astype(str).isin(ids)].copy()
        logger.info("Filtered to %d rows for: %s", len(df), ids)

    # Length filter: skip very large structures (relax is the bottleneck)
    if args.max_len and "SEQUENCE_LENGTH" in df.columns:
        before = len(df)
        lengths = pd.to_numeric(df["SEQUENCE_LENGTH"], errors="coerce")
        df = df[lengths <= args.max_len].copy()
        skipped = before - len(df)
        if skipped:
            logger.info("Length filter (<= %d aa): %d rows kept, %d skipped",
                        args.max_len, len(df), skipped)

    # ── Deduplicate input rows ────────────────────────────────────────────
    # The normalized datasets repeat each (WT, mutant, ligand) combination
    # across metrics, which would otherwise trigger the same expensive
    # computation (and relax) twice. Keep one row per unique job.
    dedup_keys = [c for c in ["WT_SEQID", "MUT_SEQID", "SUBSTITUTION", "ligand_name"]
                  if c in df.columns]
    if dedup_keys:
        before = len(df)
        df = df.drop_duplicates(subset=dedup_keys).reset_index(drop=True)
        if len(df) < before:
            logger.info("Deduplicated input: %d → %d unique rows (keys: %s)",
                        before, len(df), dedup_keys)

    mut_col = "MUT_SEQID" in df.columns
    if mut_col:
        wt_rows  = df[df["MUT_SEQID"].isna()  | (df["MUT_SEQID"].astype(str).str.strip() == "")]
        mut_rows = df[df["MUT_SEQID"].notna() & (df["MUT_SEQID"].astype(str).str.strip() != "")]
    else:
        wt_rows  = df
        mut_rows = pd.DataFrame()

    logger.info("Tasks — WT: %d  |  Mutants: %d", len(wt_rows), len(mut_rows))

    wt_results: dict[tuple, dict] = {}   # keyed by (wt_seqid, ligand)
    final_rows: list[dict]      = []

    # Phase 1 — WT
    if not args.only_mutants:
        logger.info("─── Phase 1: WT runs ───")
        wt_fn = process_wt_apo if apo_mode else process_wt
        with ThreadPoolExecutor(max_workers=args.n_workers_batch) as ex:
            futures = {
                ex.submit(wt_fn, row, args, logger): row
                for _, row in wt_rows.iterrows()
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="WT Phase"):
                result = fut.result()
                if result:
                    if apo_mode:
                        wt_key = result["wt_seqid"]
                        lig    = "apo"
                    else:
                        wt_key = (result["wt_seqid"], result["ligand"])
                        lig    = result["ligand"]
                    wt_results[wt_key] = result
                    final_rows.append({
                        "wt_seqid":  result["wt_seqid"],
                        "ligand":    lig,
                        "dG_WT":     result["dG_WT"],
                        "mutation":  None,
                        "mut_seqid": None,
                        "dG_Mutant": None,
                        "ddG":       None,
                    })
    else:
        logger.info("─── Skipping WT phase (--only_mutants) ───")
        outputs_dir = base_dir / "Outputs"
        for _, row in wt_rows.iterrows():
            seq_id = str(row["WT_SEQID"])
            if apo_mode:
                e_csv = outputs_dir / f"{seq_id}_apo_results" / f"APO_{seq_id}.csv"
                if e_csv.exists():
                    wt_results[seq_id] = {
                        "wt_seqid": seq_id,
                        "dG_WT": float(pd.read_csv(e_csv).iloc[0]["Enzyme_energy"]),
                    }
                continue
            ligand = _clean_ligand_name(str(row["ligand_name"]))
            dg_csv = outputs_dir / f"{seq_id}_{ligand}_results" / f"DG_{seq_id}.csv"
            if dg_csv.exists():
                best = pd.read_csv(dg_csv).sort_values("dG").iloc[0]
                wt_results[(seq_id, ligand)] = {
                    "wt_seqid": seq_id,
                    "ligand":   ligand,
                    "dG_WT":    float(best["dG"]),
                }
            else:
                logger.warning("[--only_mutants] WT CSV not found: %s", dg_csv)

    # Phase 2 — Mutants
    if not args.only_wt and not mut_rows.empty:
        logger.info("─── Phase 2: Mutant runs ───")
        mut_fn = process_mutant_apo if apo_mode else process_mutant
        with ThreadPoolExecutor(max_workers=args.n_workers_batch) as ex:
            futures = {
                ex.submit(mut_fn, row, wt_results, args, logger): row
                for _, row in mut_rows.iterrows()
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Mutant Phase"):
                result = fut.result()
                if result:
                    final_rows.append(result)
    elif args.only_wt:
        logger.info("─── Skipping mutant phase (--only_wt) ───")

    # Write report
    if not final_rows:
        logger.warning("No results collected — report not written.")
        return 0

    report_df = pd.DataFrame(final_rows, columns=[
        "wt_seqid", "ligand", "dG_WT", "mutation", "mut_seqid", "dG_Mutant", "ddG",
    ])
    # Safety net: drop any residual duplicate rows in the final report
    report_df = report_df.drop_duplicates(
        subset=["wt_seqid", "ligand", "mutation", "mut_seqid"]
    ).reset_index(drop=True)
    report_df["_is_mut"] = report_df["mutation"].notna().astype(int)
    report_df = (
        report_df
        .sort_values(["wt_seqid", "_is_mut", "ddG"])
        .drop(columns="_is_mut")
        .reset_index(drop=True)
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(report_path, index=False)

    logger.info("=" * 60)
    logger.info("Report → %s  (%d rows)", report_path, len(report_df))
    logger.info("  WT completed : %d", report_df["mutation"].isna().sum())
    logger.info("  Mutants done : %d", report_df["mutation"].notna().sum())
    logger.info("=" * 60)
    print(report_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
