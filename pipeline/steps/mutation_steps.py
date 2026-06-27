"""
ENERGY PREDICTION PIPELINE — Mutation steps
Author: Maurizio Hernández Díaz

Steps
-----
MutantRelaxation  :  WT Complex → mutated, repacked, minimised complex
DDGCalculation    :  Score mutant complex / enzyme / ligand → ΔΔG

ΔΔG method
----------
    ΔG_WT  = E(WT_complex)  − E(WT_enzyme)  − E(ligand)
    ΔG_MUT = E(MUT_complex) − E(MUT_enzyme) − E(ligand)
    ΔΔG    = ΔG_MUT − ΔG_WT

Both ΔG calculations decompose systems with the SAME atom count,
so the mutation-induced atom difference cancels out in the subtraction.
"""
from __future__ import annotations
import json
import shutil
import subprocess as _sp
import sys
import sys
import sys
from pathlib import Path
from functools import lru_cache
import pandas as pd

from ..base import PipelineStep
from ..config import PipelineConfig
from ..exceptions import StepExecutionError, StepInputError

_AA1TO3 = {
    "A":"ALA","R":"ARG","N":"ASN","D":"ASP","C":"CYS",
    "Q":"GLN","E":"GLU","G":"GLY","H":"HIS","I":"ILE",
    "L":"LEU","K":"LYS","M":"MET","F":"PHE","P":"PRO",
    "S":"SER","T":"THR","W":"TRP","Y":"TYR","V":"VAL",
}


def parse_mutation(code: str) -> tuple[str, int, str]:
    import re
    m = re.match(r"([A-Z]{1,3})(\d+)([A-Z]{1,3})$", code.strip().upper())
    if not m:
        raise StepInputError(
            f"Unrecognised mutation format: '{code}'. Use 'A150L' or 'ALA150LEU'."
        )
    orig, pos, new = m.group(1), int(m.group(2)), m.group(3)
    orig3 = orig if len(orig) == 3 else _AA1TO3.get(orig)
    new3  = new  if len(new)  == 3 else _AA1TO3.get(new)
    if not orig3 or not new3:
        raise StepInputError(f"Unrecognised amino acid in '{code}'.")
    return orig3, pos, new3


@lru_cache(maxsize=None)
class MutantRelaxation(PipelineStep):
    """
    Apply a point mutation to the WT complex, repack and minimise.

    Outputs:
        mutant_dir / Mutant_Complex.pdb   (protein + ligand)
        mutant_dir / Mutant_Enzyme.pdb    (protein only — for DDG)
    """

    def __init__(
        self,
        config: PipelineConfig,
        mutant_dir: Path,
        rostit_script: Path,
    ):
        super().__init__(config)
        self.mutant_dir    = Path(mutant_dir)
        self.rostit_script = Path(rostit_script)

    def _validate(self) -> None:
        self._require_file(self.config.wt_complex_pdb, "WT Complex PDB")
        self._require_file(self.config.ligand_params,  "ligand .params")
        self._require_file(self.rostit_script,         "rostit_worker.py")
        self._require_param(self.config.mutation_code, "mutation_code")

    def _get_ligand_name_from_params(self, params_path: Path) -> str:
        try:
            with open(params_path) as f:
                for line in f:
                    if line.startswith("NAME"):
                        return line.split()[1].strip()
        except Exception:
            pass
        return "LG1"

    def run(self) -> bool:
        self._ensure_dir(self.mutant_dir)
        py  = sys.executable
        out = self.mutant_dir / "Mutant_Complex.pdb"

        ligand_code = self._get_ligand_name_from_params(self.config.ligand_params)

        cmd = [
            py, str(self.rostit_script),
            "--complex",  str(self.config.wt_complex_pdb),
            "--params",   str(self.config.ligand_params),
            "--mutation", self.config.mutation_code,
            "--output",   str(out),
            "--ligand",   ligand_code,
        ]

        self._run_subprocess(cmd, cwd=self.mutant_dir, label="MutantRelaxation")

        if not out.exists():
            raise StepExecutionError(f"Mutant_Complex.pdb not generated: {out}")

        enzyme_out = self.mutant_dir / "Mutant_Enzyme.pdb"
        if not enzyme_out.exists():
            raise StepExecutionError(
                f"Mutant_Enzyme.pdb not generated — rostit_worker.py may be outdated."
            )

        self.result = out
        return True


# ─────────────────────────────────────────────────────────────────────────
# Step 2: ΔΔG calculation
# ─────────────────────────────────────────────────────────────────────────
class DDGCalculation(PipelineStep):
    """
    Compute ΔΔG = ΔG_MUT − ΔG_WT using:

        ΔG_MUT = E(Mutant_Complex) − E(Mutant_Enzyme) − E(Ligand)

    IMPORTANT:  -e receives Mutant_Enzyme.pdb (not the WT enzyme),
    so both sides of the subtraction have the same atom count.
    """

    def __init__(
        self,
        config: PipelineConfig,
        mutant_dir: Path,
        script_path: Path,
    ):
        super().__init__(config)
        self.mutant_dir   = Path(mutant_dir)
        self._script_path = Path(script_path)

    def _validate(self) -> None:
        self._require_file(
            self.mutant_dir / "Mutant_Complex.pdb", "Mutant Complex PDB"
        )
        self._require_file(
            self.mutant_dir / "Mutant_Enzyme.pdb", "Mutant Enzyme PDB"
        )
        self._require_file(self.config.wt_energy_csv, "WT energy CSV")
        self._require_file(self._script_path,         "Step3dE script")
        self._require_file(self.config.ligand_params,  "ligand .params")

    def run(self) -> bool:
        py       = sys.executable
        mut_pdb  = self.mutant_dir / "Mutant_Complex.pdb"
        mut_enz  = self.mutant_dir / "Mutant_Enzyme.pdb"   # ← FIXED: mutant enzyme
        out_csv  = self.mutant_dir / f"DDG_{self.config.mutation_code}.csv"
        tmp_csv  = self.mutant_dir / "mutant_energy.csv"

        # ── Read WT best dG ──────────────────────────────────────────────
        wt_df = pd.read_csv(self.config.wt_energy_csv)
        if wt_df.empty or "dG" not in wt_df.columns:
            raise StepExecutionError("WT energy CSV is empty or missing 'dG' column.")
        dg_wt = float(wt_df.sort_values("dG").iloc[0]["dG"])

        # ── Score mutant complex / enzyme / ligand ────────────────────────
        cmd = [
            py, str(self._script_path),
            "-c", str(mut_pdb),
            "-l", str(self.config.wt_mapped_ligand),
            "-e", str(mut_enz),                          # ← FIXED
            "-p", str(self.config.ligand_params),
            "--pose_name", f"mutant_{self.config.mutation_code}",
            "--out_csv",   str(tmp_csv),
        ]

        self._run_subprocess(
            cmd,
            cwd=self.mutant_dir,
            label=f"DDG_{self.config.mutation_code}",
        )

        if not tmp_csv.exists():
            raise StepExecutionError(
                "Step3dE failed to generate energy CSV for mutant."
            )

        mut_df = pd.read_csv(tmp_csv)
        dg_mut = float(mut_df.iloc[0]["dG"])
        ddg    = dg_mut - dg_wt

        result = {
            "mutation":   self.config.mutation_code,
            "wt_seqid":   self.config.wt_seqid,
            "mut_seqid":  self.config.mut_seqid,
            "ligand":     self.config.ligand_name,
            "dG_WT":      dg_wt,
            "dG_Mutant":  dg_mut,
            "ddG":        ddg,
        }
        pd.DataFrame([result]).to_csv(out_csv, index=False)

        self.result = out_csv
        self.logger.info(
            "  %s  →  ΔG_WT=%.2f  ΔG_MUT=%.2f  ΔΔG=%.2f",
            self.config.mutation_code, dg_wt, dg_mut, ddg,
        )
        return True


# ─────────────────────────────────────────────────────────────────────────
# Convenience: full mutant sub-pipeline
# ─────────────────────────────────────────────────────────────────────────
class MutantPipeline:
    def __init__(self, config: PipelineConfig):
        self._config    = config
        self._steps_dir = config.pipeline_steps_dir
        self._mutant_dir = (
            config.outputs_dir
            / f"{config.wt_seqid}_{config.ligand_name}_results"
            / f"mutant_{config.mutation_code}"
        )

    def run(self) -> bool:
        rostit_worker = self._steps_dir / "rostit_worker.py"
        step3de       = self._steps_dir / "Step3dE_Relaxation_energies_obtention.py"

        steps = [
            MutantRelaxation(self._config, self._mutant_dir, rostit_worker),
            DDGCalculation(self._config,   self._mutant_dir, step3de),
        ]
        for step in steps:
            if not step.execute():
                return False
        return True
