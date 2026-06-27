"""
ENERGY PREDICTION PIPELINE — Ligand preparation steps
Author: Maurizio Hernández Díaz
Steps:
-----
SmilesToSDF        (Step 1-L)  SMILES  → .sdf          [RDKit]
SDFToMol2          (Step 2-L)  .sdf    → .mol2          [OpenBabel subprocess]
ParamsGeneration   (Step 3-L)  .mol2   → .params + .pdb [Rosetta molfile_to_params]
PrepareLigand      (Step 4-L)  .sdf    → .pdbqt         [Meeko subprocess]
"""
from __future__ import annotations
import shutil
import json
import subprocess as _sp
import sys
import sys
import sys
from pathlib import Path
from ..base import PipelineStep, ScriptStepMixin
from ..config import PipelineConfig
from ..exceptions import StepExecutionError, StepInputError


class SmilesToSDF(PipelineStep):
    """
    Convert a SMILES string to a 3-D SDF file using RDKit + MMFF94.
    Inputs  : config.smiles, config.ligand_name
    Output  : config.ligand_sdf
    """

    def _validate(self) -> None:
        self._require_param(self.config.smiles,      "smiles")
        self._require_param(self.config.ligand_name, "ligand_name")

    def run(self) -> bool:
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
        except ImportError as exc:
            raise StepExecutionError("RDKit is not installed.") from exc

        name = self.config.ligand_name
        self.logger.info("  Processing ligand: %s", name)

        out_dir = self._ensure_dir(self.config.ligand_dir)
        sdf_path = self.config.ligand_sdf

        mol = Chem.MolFromSmiles(self.config.smiles)
        if mol is None:
            raise StepInputError(f"Invalid SMILES string: {self.config.smiles!r}")

        mol = Chem.AddHs(mol)

        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise StepExecutionError("3-D embedding failed for this molecule.")

        status = AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
        if   status == 0:  self.logger.info("  MMFF94 minimisation converged.")
        elif status == 1:  self.logger.warning("  MMFF94 minimisation did NOT converge in 500 iterations.")
        else:              raise StepExecutionError("MMFF94 force field unavailable for this molecule.")

        mol.SetProp("_Name", name)
        writer = Chem.SDWriter(str(sdf_path))
        writer.write(mol)
        writer.close()
        self.result = sdf_path
        self.logger.info("  Written: %s", sdf_path)
        return True


# ──────────────────────────────────────────────────────────────────────────
# Step 2-L  :  SDF → Mol2  (OpenBabel)
# ──────────────────────────────────────────────────────────────────────────
class SDFToMol2(PipelineStep):
    """
    Convert the ligand SDF to MOL2 format using obabel.
    Inputs  : config.ligand_sdf
    Output  : config.ligand_mol2
    """
    def _validate(self) -> None:
        self._require_file(self.config.ligand_sdf, "ligand SDF")

    def run(self) -> bool:
        sdf   = self.config.ligand_sdf
        mol2  = self.config.ligand_mol2

        self._run_subprocess(
            [
                "obabel", str(sdf), "-O", str(mol2),
            ],
            cwd=self.config.ligand_dir,
            label="obabel SDF→Mol2 (Conda)",
        )

        if not mol2.exists():
            raise StepExecutionError(f"obabel did not produce {mol2}")
        self.result = mol2
        self.logger.info("  Written: %s", mol2)
        return True


# ──────────────────────────────────────────────────────────────────────────
# Step 3-L  :  Mol2 → .params + .pdb  (Rosetta molfile_to_params)
# ──────────────────────────────────────────────────────────────────────────
class ParamsGeneration(PipelineStep):
    """
    Generate Rosetta .params and PDB representation files from a MOL2 ligand.
    Delegates to Step3L_molfile_to_params.py  (Rosetta Commons).

    Inputs  : config.ligand_mol2
    Outputs : config.ligand_params, config.ligand_params_pdb

    FIX: uses pyrosetta env Python (needs rosetta_py), passes --clobber.
    """

    def __init__(self, config: PipelineConfig, script_path: Path):
        super().__init__(config)
        self._script_path = Path(script_path)

    def _validate(self) -> None:
        self._require_file(self.config.ligand_mol2, "ligand MOL2")
        self._require_file(self._script_path,       "Step3L_molfile_to_params.py")

    def run(self) -> bool:
        mol2        = self.config.ligand_mol2
        ligand_name = self.config.ligand_name

        # Step3L needs rosetta_py → must run under pyrosetta env Python
        python_bin = sys.executable

        cmd = [
            python_bin,
            str(self._script_path),
            str(mol2),
            "--ligand_name", ligand_name,
            "--clobber",                      # ← FIX: prevents exit-code-4
        ]

        self._run_subprocess(
            cmd,
            cwd=self.config.pipeline_steps_dir,
            label="Step3L_molfile_to_params",
        )

        params = self.config.ligand_params
        if not params.exists():
            raise StepExecutionError(f"Expected .params file not created: {params}")

        self.result = params
        self.logger.info("  Written: %s", params)
        return True


# ──────────────────────────────────────────────────────────────────────────
# Step 4-L  :  SDF → PDBQT  (Meeko mk_prepare_ligand)
# ──────────────────────────────────────────────────────────────────────────
class PrepareLigand(PipelineStep):
    """
    Prepare the ligand PDBQT for Vina docking using Meeko.
    Delegates to Step4L_mk_prepare_ligand.py.

    Inputs  : config.ligand_sdf
    Output  : config.ligand_pdbqt

    FIX: uses meeko env Python (needs meeko + rdkit).
    """

    def __init__(self, config: PipelineConfig, script_path: Path):
        super().__init__(config)
        self._script_path = Path(script_path)

    def _validate(self) -> None:
        self._require_file(self.config.ligand_sdf, "ligand SDF")
        self._require_file(self._script_path,      "Step4L_mk_prepare_ligand.py")
        self._require_param(self.config.enzyme_code, "enzyme_code (--code)")

    def run(self) -> bool:
        sdf       = self.config.ligand_sdf
        out_pdbqt = self.config.ligand_pdbqt

        # Step4L needs meeko → must run under meeko env Python
        python_bin = sys.executable

        cmd = [
            python_bin,
            str(self._script_path),
            "-i",  str(sdf),
            "-o",  str(out_pdbqt),
            "--add_index_map",
            "--code", self.config.enzyme_code,
        ]

        self._run_subprocess(
            cmd,
            cwd=self.config.pipeline_steps_dir,
            label="Step4L_mk_prepare_ligand",
        )

        if not out_pdbqt.exists():
            raise StepExecutionError(f"Meeko did not produce {out_pdbqt}")

        self.result = out_pdbqt
        self.logger.info("  Written: %s", out_pdbqt)
        return True


# ──────────────────────────────────────────────────────────────────────────
# Convenience: full ligand sub-pipeline
# ──────────────────────────────────────────────────────────────────────────
class LigandPipeline:
    """Runs all four ligand preparation steps in sequence."""

    def __init__(self, config: PipelineConfig, steps_dir: Path):
        self._steps = [
            SmilesToSDF(config),
            SDFToMol2(config),
            ParamsGeneration(config, steps_dir / "Step3L_molfile_to_params.py"),
            PrepareLigand(config,    steps_dir / "Step4L_mk_prepare_ligand.py"),
        ]

    def run(self) -> bool:
        for step in self._steps:
            if not step.execute():
                return False
        return True
