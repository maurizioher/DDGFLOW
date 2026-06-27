"""
ENERGY PREDICTION PIPELINE — Energy calculation steps
Author: Maurizio Hernández Díaz  |  OOP refactor 2026

Steps
-----
PoseExtraction    (Step 1-dE)  results.pdbqt  → pose{N}/pose{N}.pdb  [obabel]
LigandMapping     (Step 2-dE)  vina PDB + pdbqt index → mapped PDB   [ProDy]
ComplexAssembly   (Step 2-dE)  enzyme PDB + mapped ligand → Complex.pdb
EnergyCalculation (Step 3-dE)  Complex + parts → ΔG via PyRosetta
EnergyAggregator              Collect all pose CSVs → summary table
"""
from __future__ import annotations
import shutil
import json
import subprocess as _sp
import sys
import sys
import sys
from pathlib import Path
from typing import Optional
import numpy as np
from ..base import PipelineStep
from ..config import PipelineConfig
from ..exceptions import StepExecutionError, StepInputError


class PoseExtraction(PipelineStep):
    """
    Split the multi-model Vina PDBQT into individual pose PDB files,
    one per subdirectory:  pose1/pose1.pdb, pose2/pose2.pdb, …

    Inputs  : config.results_dir / results.pdbqt
    Outputs : pose{N}/ directories inside config.results_dir
    """

    def _validate(self) -> None:
        self._require_file(
            self.config.results_dir / "results.pdbqt", "docking results PDBQT"
        )

    def run(self) -> bool:
        results_dir = self.config.results_dir
        pdbqt_file  = results_dir / "results.pdbqt"

        self._run_subprocess(
            [
                "obabel", "-ipdbqt", str(pdbqt_file),
                "-opdb", "-O", str(results_dir / "pose.pdb"),
                "-m",
            ],
            cwd=results_dir,
            label="obabel PDBQT→PDB split",
        )

        # Move each pose*.pdb into its own subdirectory
        pose_dirs = []
        for pdb in sorted(results_dir.glob("pose*.pdb")):
            dname = results_dir / pdb.stem
            dname.mkdir(exist_ok=True)
            shutil.move(str(pdb), str(dname / pdb.name))
            pose_dirs.append(dname)

        if not pose_dirs:
            raise StepExecutionError("No pose PDB files were produced by obabel.")

        self.result = results_dir
        self.logger.info("  Extracted %d poses into %s", len(pose_dirs), results_dir)
        return True


# ─────────────────────────────────────────────────────────────────────────
# Step 2-dE  :  Ligand mapping  (inline port of Mapping.py)
# ─────────────────────────────────────────────────────────────────────────
class LigandMapping(PipelineStep):
    """
    Re-map Vina pose atom coordinates to Rosetta-compatible names using the
    REMARK INDEX MAP in the ligand PDBQT.
    """

    def __init__(self, config: PipelineConfig, results_dir: Path):
        super().__init__(config)
        self.results_dir = Path(results_dir)

    def _validate(self) -> None:
        self._require_file(self.config.ligand_pdbqt, "ligand PDBQT with INDEX MAP")
        self._require_file(self.config.ligand_params_pdb, "ligand params PDB")

    def run(self) -> bool:
        try:
            from prody import parsePDB, writePDB, AtomGroup
        except ImportError as exc:
            raise StepExecutionError("ProDy is required: pip install prody") from exc

        root = self.results_dir
        if root.name.startswith("pose"):
            root = root.parent

        pose_subdirs = sorted([d for d in root.glob("pose*") if d.is_dir()])
        if not pose_subdirs:
            self.logger.error("No 'pose*' directories found in %s", root)
            return False

        premap  = self._read_index_map(self.config.ligand_pdbqt)
        mapping = {v: k for k, v in zip(premap[::2], premap[1::2])}
        atompdb = parsePDB(str(self.config.ligand_params_pdb))

        count = 0
        for p_dir in pose_subdirs:
            pose_name  = p_dir.name
            vina_pdb   = p_dir / f"{pose_name}.pdb"
            mapped_out = p_dir / f"Mapped_{pose_name}.pdb"

            if not vina_pdb.exists():
                continue

            atom = parsePDB(str(vina_pdb))
            new_coords, new_names, new_resnames = [], [], []

            for i in range(len(atom)):
                vina_idx = str(i + 1)
                if vina_idx in mapping:
                    rosetta_idx = int(mapping[vina_idx]) - 1
                    new_coords.append(atom[i].getCoords())
                    new_names.append(atompdb[rosetta_idx].getName())
                    new_resnames.append("LG1")

            if not new_coords:
                self.logger.warning("No atoms mapped for %s", pose_name)
                continue

            new_pdb = AtomGroup("Mapped_Ligand")
            new_pdb.setCoords(np.array(new_coords))
            new_pdb.setNames(new_names)
            new_pdb.setResnames(new_resnames)
            new_pdb.setOccupancies([1.0] * len(new_names))
            new_pdb.setResnums([1] * len(new_names))

            writePDB(str(mapped_out), new_pdb)
            count += 1

        self.result = self.results_dir
        self.logger.info("  Successfully mapped %d poses in %s", count, root)
        return True

    @staticmethod
    def _read_index_map(pdbqt_path: Path) -> list[str]:
        premap: list[str] = []
        with open(pdbqt_path) as fh:
            for line in fh:
                if line.startswith("REMARK INDEX MAP"):
                    premap.extend(line.split()[3:])
        if not premap:
            raise StepInputError(f"No REMARK INDEX MAP found in {pdbqt_path}")
        return premap


# ─────────────────────────────────────────────────────────────────────────
# Step 2-dE (b)  :  Enzyme PDB + mapped ligand → Complex.pdb
# ─────────────────────────────────────────────────────────────────────────
class ComplexAssembly(PipelineStep):
    """
    Concatenate the enzyme PDB and the mapped ligand PDB into Complex.pdb.
    """

    def __init__(self, config: PipelineConfig, results_dir: Path):
        super().__init__(config)
        self.results_dir = Path(results_dir)

    def _validate(self) -> None:
        self._require_file(self.config.best_model_pdb, "best enzyme PDB")
        if not any(self.results_dir.glob("pose*/")):
            raise StepInputError(f"No pose directories found in {self.results_dir}")

    def run(self) -> bool:
        enzyme_pdb_text = self.config.best_model_pdb.read_text()
        pose_subdirs    = sorted(self.results_dir.glob("pose*/"))
        count = 0

        for p_dir in pose_subdirs:
            pose_name   = p_dir.name
            mapped_pdb  = p_dir / f"Mapped_{pose_name}.pdb"
            complex_pdb = p_dir / "Complex.pdb"

            if not mapped_pdb.exists():
                continue

            with open(complex_pdb, "w") as fout:
                fout.write(enzyme_pdb_text)
                if not enzyme_pdb_text.endswith("\n"):
                    fout.write("\n")
                fout.write(mapped_pdb.read_text())

            count += 1

        self.result = self.results_dir
        self.logger.info("  Assembled %d complexes in %s", count, self.results_dir)
        return True


# ─────────────────────────────────────────────────────────────────────────
# Step 3-dE  :  Complex / Ligand / Enzyme  →  ΔG  (PyRosetta)
# ─────────────────────────────────────────────────────────────────────────
class EnergyCalculation(PipelineStep):
    """
    Score Complex, isolated Ligand and isolated Enzyme with PyRosetta
    (side-chain minimisation only) and compute binding ΔG.

        ΔG = E(Complex) − E(Enzyme) − E(Ligand)

    Each pose writes its own CSV via --out_csv so there is no
    cross-pose file collision.

    Inputs  : pose_dir / Complex.pdb
              pose_dir / Mapped_{pose_name}.pdb
              config.best_model_pdb
              config.ligand_params
    Output  : pose_dir / {pose_name}_energy.csv
    """

    def __init__(
        self,
        config: PipelineConfig,
        pose_dir: Path,
        script_path: Path,
        index: str = "1",
    ):
        super().__init__(config)
        self.pose_dir     = Path(pose_dir)
        self._script_path = Path(script_path)

    def _validate(self) -> None:
        pose_name = self.pose_dir.name
        self._require_file(self.pose_dir / "Complex.pdb",
                           f"Complex.pdb ({pose_name})")
        self._require_file(self.pose_dir / f"Mapped_{pose_name}.pdb",
                           f"Mapped PDB ({pose_name})")
        self._require_file(self.config.best_model_pdb, "best enzyme PDB")
        self._require_file(self.config.ligand_params,  "ligand .params")
        self._require_file(self._script_path,
                           "Step3dE_Relaxation_energies_obtention.py")

    def run(self) -> bool:
        python_bin = sys.executable
        pose_name  = self.pose_dir.name
        out_csv    = self.pose_dir / f"{pose_name}_energy.csv"

        cmd = [
            python_bin,
            str(self._script_path),
            "-c",  str(self.pose_dir / "Complex.pdb"),
            "-l",  str(self.pose_dir / f"Mapped_{pose_name}.pdb"),
            "-e",  str(self.config.best_model_pdb),
            "-p",  str(self.config.ligand_params),
            "--pose_name", pose_name,
            "--out_csv",   str(out_csv),
        ]

        self._run_subprocess(
            cmd,
            cwd=self.pose_dir,
            label=f"EnergyCalculation_{pose_name}",
        )

        if not out_csv.exists():
            raise StepExecutionError(
                f"PyRosetta script did not produce energy CSV: {out_csv}"
            )

        self.result = out_csv
        self.logger.info("  Pose energy saved: %s", out_csv)
        return True


# ─────────────────────────────────────────────────────────────────────────
# EnergyAggregator  :  collect per-pose CSVs → DG_{code}.csv
# ─────────────────────────────────────────────────────────────────────────
class EnergyAggregator(PipelineStep):
    """
    Merge the per-pose CSV files into a ranked summary:

        results_dir / DG_{enzyme_code}.csv

    This matches config.wt_energy_csv so mutant steps and run_batch.py
    find it without any renaming.

    Input  : results_dir/pose{N}/{pose_N}_energy.csv
    Output : results_dir/DG_{enzyme_code}.csv
    """

    def __init__(self, config: PipelineConfig, index: str = "1"):
        super().__init__(config)
        self.index = index

    def _validate(self) -> None:
        pass

    def run(self) -> bool:
        try:
            import pandas as pd
        except ImportError as exc:
            raise StepExecutionError("pandas is required") from exc

        results_dir = self.config.results_dir
        enzyme_name = self.config.enzyme_code

        pose_csvs = sorted(results_dir.glob("pose*/*_energy.csv"))
        if not pose_csvs:
            self.logger.warning(
                "No per-pose energy CSVs in %s — skipping aggregation.",
                results_dir,
            )
            return True

        frames = []
        for csv_path in pose_csvs:
            try:
                frames.append(pd.read_csv(csv_path))
            except Exception as exc:
                self.logger.warning("Could not read %s: %s", csv_path, exc)

        if not frames:
            self.logger.warning("All pose CSVs were unreadable.")
            return True

        df_all   = pd.concat(frames, ignore_index=True)
        df_sorted = df_all.sort_values("dG").reset_index(drop=True)

        out_csv = results_dir / f"DG_{enzyme_name}.csv"
        df_sorted.to_csv(out_csv, index=False)

        self.result = out_csv
        self.logger.info("  WT energy summary → %s  (%d poses)", out_csv, len(df_sorted))
        print(df_sorted.to_string(index=False))
        return True


# ─────────────────────────────────────────────────────────────────────────
# Convenience: full energy calculation sub-pipeline
# ─────────────────────────────────────────────────────────────────────────
class EnergyPipeline:
    def __init__(self, config: PipelineConfig, index: str = "1"):
        self._config = config
        self._index  = index

    def run(self) -> bool:
        # STEP 1: Extract poses (creates pose1/, pose2/, …)
        if not PoseExtraction(self._config).execute():
            return False

        # STEP 2: Map & assemble all poses at once
        LigandMapping(self._config, self._config.results_dir).execute()
        ComplexAssembly(self._config, self._config.results_dir).execute()

        # STEP 3: Energy per pose (loop)
        results_dir = self._config.results_dir
        pose_dirs   = sorted(results_dir.glob("pose*/"))
        script_path = (
            self._config.pipeline_steps_dir
            / "Step3dE_Relaxation_energies_obtention.py"
        )

        for pose_dir in pose_dirs:
            EnergyCalculation(
                config=self._config,
                pose_dir=pose_dir,
                script_path=script_path,
                index=self._index,
            ).execute()

        # STEP 4: Aggregate
        return EnergyAggregator(self._config, self._index).execute()
