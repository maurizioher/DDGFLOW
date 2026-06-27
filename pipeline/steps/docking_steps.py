"""
ENERGY PREDICTION PIPELINE — Docking steps
Author: Maurizio Hernández Díaz  

Steps
-----
DockingConfigCreator  (Step 0-D)  P2Rank CSV → Vina config .txt
VinaDocking           (Step 1-D)  PDBQT × 2 + config → docking results
"""
from __future__ import annotations
import sys
from pathlib import Path
from ..base import PipelineStep
from ..config import PipelineConfig
from ..exceptions import StepExecutionError, StepInputError


# ─────────────────────────────────────────────────────────────────────────────
# Step 0-D  :  P2Rank CSV → Vina config txt
# ─────────────────────────────────────────────────────────────────────────────

class DockingConfigCreator(PipelineStep):
    """
    Parse the top P2Rank pocket and write the Vina configuration file.
    Can also accept manually supplied (x, y, z) box-centre coordinates,
    useful when skipping P2Rank or overriding its prediction.
    Inputs  : config.enzyme_pdbqt, config.ligand_pdbqt
              Either config.p2rank_results_dir (CSV) or explicit center coords
    Output  : config.docking_config_txt
    """

    def __init__(
        self,
        config: PipelineConfig,
        center: tuple[float, float, float] | None = None,
    ):
        super().__init__(config)
        self._center = center   # override: (cx, cy, cz)

    def _validate(self) -> None:
        self._require_file(self.config.enzyme_pdbqt, "receptor PDBQT")
        self._require_file(self.config.ligand_pdbqt, "ligand PDBQT")

    def run(self) -> bool:
        self._ensure_dir(self.config.docking_dir)

        # ── resolve box centre ────────────────────────────────────────────
        if self._center is not None:
            cx, cy, cz = self._center
            self.logger.info("  Using manually supplied box centre: (%.2f, %.2f, %.2f)",
                             cx, cy, cz)
        else:
            cx, cy, cz = self._parse_p2rank_csv()
            self.logger.info("  P2Rank box centre: (%.2f, %.2f, %.2f)", cx, cy, cz)

        # ── write config ──────────────────────────────────────────────────
        sx, sy, sz = self.config.box_size
        config_path = self.config.docking_config_txt

        with open(config_path, "w") as f:
            f.write(f"receptor = {self.config.enzyme_pdbqt}\n")
            f.write(f"ligand   = {self.config.ligand_pdbqt}\n")
            f.write(f"center_x = {cx}\n")
            f.write(f"center_y = {cy}\n")
            f.write(f"center_z = {cz}\n")
            f.write(f"size_x   = {sx}\n")
            f.write(f"size_y   = {sy}\n")
            f.write(f"size_z   = {sz}\n")
            f.write(f"exhaustiveness = {self.config.exhaustiveness}\n")
            f.write(f"energy_range   = {self.config.energy_range}\n")
            f.write(f"num_modes      = {self.config.n_poses}\n")

        self.result = config_path
        self.logger.info("  Config written: %s", config_path)
        return True

    # ── helpers ───────────────────────────────────────────────────────────

    def _parse_p2rank_csv(self) -> tuple[float, float, float]:
        try:
            import pandas as pd
        except ImportError as exc:
            raise StepExecutionError("pandas is required: pip install pandas") from exc

        csv_name  = f"{self.config.enzyme_code}_cleaned_BEST.pdb_predictions.csv"
        csv_path  = self.config.p2rank_results_dir / csv_name
        self._require_file(csv_path, "P2Rank predictions CSV")

        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        row = df.iloc[0]
        return float(row["center_x"]), float(row["center_y"]), float(row["center_z"])


# ─────────────────────────────────────────────────────────────────────────────
# Step 1-D  :  Vina docking
# ─────────────────────────────────────────────────────────────────────────────

class VinaDocking(PipelineStep):
    """
    Run AutoDock Vina to produce docking poses.

    Inputs  : config.docking_config_txt
    Output  : config.results_dir / results.pdbqt
    """

    def _validate(self) -> None:
        self._require_file(self.config.docking_config_txt, "Vina config .txt")
        self._require_param(self.config.vina_exe, "vina_exe")

    def run(self) -> bool:
        out_dir = self._ensure_dir(self.config.results_dir)
        raw_out = out_dir / "results.pdbqt"

        self._run_subprocess(
            [
                self.config.vina_exe,
                "--config", str(self.config.docking_config_txt),
                "--out",    str(raw_out),
            ],
            label="AutoDock Vina",
        )

        if not raw_out.exists():
            raise StepExecutionError(f"Vina did not produce output: {raw_out}")

        self.result = raw_out
        self.logger.info("  Docking poses: %s", raw_out)
        return True


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: full docking sub-pipeline
# ─────────────────────────────────────────────────────────────────────────────

class DockingPipeline:
    """
    Runs config creation + Vina docking.

    Parameters
    ----------
    center : optional (x, y, z) to override P2Rank prediction
    """

    def __init__(
        self,
        config: PipelineConfig,
        center: tuple[float, float, float] | None = None,
    ):
        self._steps = [
            DockingConfigCreator(config, center),
            VinaDocking(config),
        ]

    def run(self) -> bool:
        for step in self._steps:
            if not step.execute():
                return False
        return True
