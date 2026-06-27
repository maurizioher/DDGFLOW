"""
ENERGY PREDICTION PIPELINE — Enzyme preparation steps
Author: Maurizio Hernández Díaz  | 

Steps
-----
CleanPDB              (Step 1-E)  Raw PDB     → cleaned PDB + FASTA  [Step1E_clean_pdb.py]
EnzymeRelaxation      (Step 2-E)  Cleaned PDB → relaxed models       [Step2E_Enzyme_Relaxation.py]
PrepareReceptor       (Step 3-E)  Best PDB    → receptor PDBQT       [Step3E_mk_prepare_receptor.py]
BindingSitePrediction (Step 4-E)  Best PDB    → P2Rank CSV           [p2rank subprocess]

All script-based steps delegate to their original .py files via ScriptStepMixin —
no PyRosetta logic is duplicated here.
"""
from __future__ import annotations
import shutil
from pathlib import Path
from ..base import PipelineStep, ScriptStepMixin
from ..config import PipelineConfig
from ..exceptions import StepExecutionError, StepInputError, ExternalToolError
import json
import pandas as pd
import os
import subprocess as _sp
import sys
import sys
import sys

class CleanPDB(PipelineStep, ScriptStepMixin):
    """
    Prepare a raw PDB for Rosetta: renumber residues, fix modified residues,
    remove zero-occupancy atoms, write FASTA.
 
    Delegates to Step1E_clean_pdb.py  (Baker Lab / Rosetta Commons).
 
    Inputs  : raw_pdb_path, config.chain_id
    Output  : config.enzyme_cleaned_pdb
    """
 
    def __init__(self, config: PipelineConfig, script_path: Path, raw_pdb: Path):
        super().__init__(config)
        self._script_path = Path(script_path)
        self.raw_pdb = Path(raw_pdb)
 
    def _validate(self) -> None:
        self._require_file(self.raw_pdb,       "raw PDB input")
        self._require_file(self._script_path,  "Step1E_clean_pdb.py")
        self._require_param(self.config.chain_id, "chain_id")
 
    def run(self) -> bool:
        python_bin = sys.executable
        import subprocess as _sp, sys as _sys
        cmd = [python_bin, str(self._script_path), self.raw_pdb.name, self.config.chain_id]
        proc = _sp.run(cmd, cwd=self.raw_pdb.parent, capture_output=True, text=True)
        if proc.stdout.strip():
            self.logger.debug("  stdout: %s", proc.stdout.strip())
        if proc.stderr.strip():
            self.logger.warning("  clean_pdb warnings: %s", proc.stderr.strip())
        cleaned = self.config.enzyme_cleaned_pdb
        if not cleaned.exists():
            raise StepExecutionError(
                "Cleaned PDB not produced (exit " + str(proc.returncode) + ").\n"
                + proc.stderr.strip()
            )
        self.result = cleaned
        self.logger.info("  Cleaned PDB: %s", cleaned)
        return True


# ─────────────────────────────────────────────────────────────────────────────
# Step 2-E  :  EnzymeRelaxation
# ─────────────────────────────────────────────────────────────────────────────

class EnzymeRelaxation(PipelineStep, ScriptStepMixin):
    def __init__(self, config: PipelineConfig, script_path: Path):
        super().__init__(config)
        self._script_path = Path(script_path)

    def _validate(self) -> None:
        self._require_file(self.config.enzyme_cleaned_pdb, "cleaned PDB")
        self._require_file(self._script_path, "Step2E_Enzyme_Relaxation.py")

    def run(self) -> bool:
        python_bin = sys.executable
        cmd = [
            python_bin,
            str(self._script_path),
            "--input",   str(self.config.enzyme_cleaned_pdb),
            "--nstruct", str(self.config.n_relax_structs),
            "--cycles",  str(self.config.relax_cycles),
            "--code",    self.config.enzyme_code,
            "--n_workers", str(self.config.n_workers_relax),
        ]

        self._run_subprocess(cmd, cwd=self.config.pipeline_steps_dir, label="EnzymeRelaxation")

        best = self.config.best_model_pdb
        if not best.exists():
            raise StepExecutionError(f"Best model no encontrado: {best}")

        self.result = best
        self.logger.info("  Best model: %s", best)
        return True

# ─────────────────────────────────────────────────────────────────────────────
# Step 3-E  :  Best PDB → receptor PDBQT  (Meeko)
# ─────────────────────────────────────────────────────────────────────────────

class PrepareReceptor(PipelineStep, ScriptStepMixin):
    def __init__(self, config: PipelineConfig, script_path: Path):
        super().__init__(config)
        self._script_path = Path(script_path)

    def _validate(self) -> None:
        self._require_file(self.config.best_model_pdb, "best relaxed model PDB")
        self._require_file(self._script_path,          "Step3E_mk_prepare_receptor.py")
        self._require_param("", "meeko_env")

    def run(self) -> bool:
        python_bin = sys.executable
        
        self._ensure_dir(self.config.enzyme_pdbqt.parent)

        cmd = [
            python_bin,
            str(self._script_path),
            "-i",  str(self.config.best_model_pdb),
            "--code", self.config.enzyme_code,
            "-o",  str(self.config.enzyme_pdbqt),
            "-j", "-p",
        ]

        self._run_subprocess(cmd, cwd=self.config.pipeline_steps_dir, label="PrepareReceptor")

        if not self.config.enzyme_pdbqt.exists():
            raise StepExecutionError(
                f"Receptor PDBQT not produced: {self.config.enzyme_pdbqt}"
            )

        self.result = self.config.enzyme_pdbqt
        self.logger.info("  Receptor PDBQT: %s", self.result)
        return True

# ─────────────────────────────────────────────────────────────────────────────
# Step 4-E  :  Binding site prediction  (P2Rank)
# ─────────────────────────────────────────────────────────────────────────────
class BindingSitePrediction(PipelineStep):
    """
    Run P2Rank to predict the binding site coordinates.

    Inputs  : config.best_model_pdb
    Output  : P2Rank CSV  →  config.p2rank_results_dir/…_predictions.csv
    """

    def _validate(self) -> None:
        self._require_file(self.config.best_model_pdb, "best relaxed model PDB")
        self._require_param(self.config.p2rank_exe, "p2rank_exe")

    def run(self) -> bool:
        
        env_root = sys.executable
        standard_bin = env_root / "bin"
        mac_jvm_bin = env_root / "lib" / "jvm" / "bin"
        new_env = os.environ.copy()
        new_env["PATH"] = f"{standard_bin}{os.pathsep}{mac_jvm_bin}{os.pathsep}{new_env['PATH']}"
        new_env["JAVA_HOME"] = str(env_root)
        p2rank_exe_path = Path(self.config.p2rank_exe).resolve()
        p2rank_dir = p2rank_exe_path.parent 
        out_dir = self._ensure_dir(self.config.p2rank_results_dir).resolve()
        pdb_path = self.config.best_model_pdb.resolve()

        self._run_subprocess(
            [
                str(self.config.p2rank_exe),
                "predict",
                "-f", str(self.config.best_model_pdb),
                "-o", str(out_dir),
            ],
            env=new_env,
            label="p2rank predict",
        )

        csv_name = f"{self.config.best_model_pdb.name}_predictions.csv"
        csv_path = out_dir / csv_name
        if not csv_path.exists():
            raise StepExecutionError(f"P2Rank predictions CSV not found: {csv_path}")

        self.result = csv_path
        self.logger.info("  P2Rank predictions: %s", csv_path)
        return True

    def get_top_pocket(self) -> tuple[float, float, float]:
        """Return (x, y, z) coordinates of the top-ranked pocket."""
        if self.result is None or not self.result.exists():
            raise StepExecutionError("Run BindingSitePrediction first.")
        df = pd.read_csv(self.result)
        df.columns = df.columns.str.strip()
        row = df.iloc[0]
        return float(row["center_x"]), float(row["center_y"]), float(row["center_z"])

#─────────────────────────────────────────────────────-------------------------
# Convenience: full enzyme sub-pipeline
# ─────────────────────────────────────────────────────────────────────────────

class EnzymePipeline:
    """Runs all four enzyme preparation steps in sequence."""
    def __init__(self, config: PipelineConfig, steps_dir: Path, raw_pdb: Path):
        self._steps = [
            CleanPDB(config, steps_dir / "Step1E_clean_pdb.py", raw_pdb),
            
            EnzymeRelaxation(
                config, 
                script_path=steps_dir / "Step2E_Enzyme_Relaxation.py"
            ),
            
            PrepareReceptor(config,  steps_dir / "Step3E_mk_prepare_receptor.py"),
            BindingSitePrediction(config),
        ]

    def run(self) -> bool:
        for step in self._steps:
            if not step.execute():
                return False
        return True