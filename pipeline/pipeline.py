"""
ENERGY PREDICTION PIPELINE — Main orchestrator
Author: Maurizio Hernández Díaz  |  OOP refactor 2026
Usage example
-------------
from pipeline import Pipeline, PipelineConfig
from pathlib import Path

cfg = PipelineConfig(
    ligand_name  = "BHET",
    enzyme_code  = "1CUS",
    smiles       = "C1=CC(=CC=C1C(=O)OCCO)C(=O)OCCO",
    chain_id     = "A",
    base_dir     = Path("/path/to/project"),
    n_relax_structs = 10,
    relax_cycles    = 3,
)

pl = Pipeline(cfg)
pl.run_ligand()
pl.run_enzyme(raw_pdb=Path("Input_files/1CUS.pdb"))
pl.run_docking()
pl.run_energy()
"""
from __future__ import annotations
import logging
import sys
from pathlib import Path
from typing import Optional
from .config import PipelineConfig
from .steps.ligand_steps import (
    SmilesToSDF, SDFToMol2, ParamsGeneration, PrepareLigand, LigandPipeline,
)
from .steps.enzyme_steps import (
    CleanPDB, EnzymeRelaxation, PrepareReceptor,
    BindingSitePrediction, EnzymePipeline,
)
from .steps.docking_steps import (
    DockingConfigCreator, VinaDocking, DockingPipeline,
)
from .steps.energy_steps import (
    PoseExtraction, LigandMapping, ComplexAssembly,
    EnergyCalculation, EnergyAggregator, EnergyPipeline,
)

from .steps.mutation_steps import MutantRelaxation, DDGCalculation, MutantPipeline
from .exceptions import PipelineError


def _setup_logging(level: int = logging.INFO) -> None:
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s  —  %(message)s"
    logging.basicConfig(level=level, format=fmt, datefmt="%H:%M:%S")


class Pipeline:
    """
    Top-level orchestrator for the Energy Prediction Pipeline.

    Each public method corresponds to one sub-pipeline (ligand, enzyme,
    docking, energy).  They can be called independently or together via
    run_all().

    Parameters
    ----------
    config      : PipelineConfig
    steps_dir   : directory containing the original *.py scripts
                  (defaults to config.pipeline_steps_dir)
    log_level   : Python logging level
    """

    def __init__(
        self,
        config: PipelineConfig,
        steps_dir: Optional[Path] = None,
        log_level: int = logging.INFO,
    ):
        _setup_logging(log_level)
        self.config    = config
        self.steps_dir = Path(steps_dir) if steps_dir else config.pipeline_steps_dir
        self.logger    = logging.getLogger("Pipeline")
        self._banner()

    # ── Sub-pipelines ─────────────────────────────────────────────────────

    def run_ligand(self) -> bool:
        """
        Full ligand preparation: SMILES → SDF → Mol2 → .params → PDBQT.
        Requires:  config.smiles, config.ligand_name, config.enzyme_code
        """
        self._section("LIGAND PREPARATION")
        ok = LigandPipeline(self.config, self.steps_dir).run()
        self._done(ok)
        return ok

    def run_enzyme(self, raw_pdb: Path) -> bool:
        """
        Full enzyme preparation: clean PDB → relax → receptor PDBQT → P2Rank.
        Requires:  config.enzyme_code, config.chain_id
        """
        self._section("ENZYME PREPARATION")
        ok = EnzymePipeline(self.config, self.steps_dir, Path(raw_pdb)).run()
        self._done(ok)
        return ok

    def run_docking(
        self,
        center: tuple[float, float, float] | None = None,
    ) -> bool:
        """
        Docking: config file creation + Vina.
        Requires:  prior run of run_ligand() and run_enzyme() (or equivalent files)
        center   : optional (cx, cy, cz) to override P2Rank prediction
        """
        self._section("DOCKING")
        ok = DockingPipeline(self.config, center).run()
        self._done(ok)
        return ok

    def run_energy(self, index: str = "1") -> bool:
        """
        Energy calculation: pose extraction → mapping → complex → ΔG.
        Requires:  prior run of run_docking()
        index    : label appended to the output CSV filename
        """
        self._section("ENERGY CALCULATION")
        ok = EnergyPipeline(self.config, index).run()
        self._done(ok)
        return ok
    
    def run_mutant(self) -> bool:
        """
        Applies a mutation to the processed WT complex and calculates ΔΔG.
        Requires: WT run completed (complex + energies).
        config must have: wt_seqid, mut_seqid, mutation_code, ligand_res_name
        """
        self._section("MUTANT  ΔΔG CALCULATION")
        ok = MutantPipeline(self.config).run()
        self._done(ok)
        return ok

    def run_all(
        self,
        raw_pdb: Path,
        center: tuple[float, float, float] | None = None,
        energy_index: str = "1",
    ) -> bool:
        """
        Run the full pipeline end-to-end.

        Parameters
        ----------
        raw_pdb       : path to the input PDB file of the enzyme
        energy_index  : label for the energy output CSV
        """
        self._section("FULL PIPELINE")
        steps = [
            ("Ligand preparation",    lambda: self.run_ligand()),
            ("Enzyme preparation",    lambda: self.run_enzyme(raw_pdb)),
            ("Docking",               lambda: self.run_docking(center)),
            ("Energy calculation",    lambda: self.run_energy(energy_index)),
        ]
        for name, fn in steps:
            self.logger.info("━━━  %s  ━━━", name)
            if not fn():
                self.logger.error("Pipeline aborted at: %s", name)
                return False

        self._section("ALL STEPS COMPLETED")
        return True

    # ── Single-step access (for advanced usage) ───────────────────────────

    # Ligand
    def step_smiles_to_sdf(self)    -> SmilesToSDF:   return SmilesToSDF(self.config)
    def step_sdf_to_mol2(self)      -> SDFToMol2:     return SDFToMol2(self.config)
    def step_params(self)           -> ParamsGeneration:
        return ParamsGeneration(self.config, self.steps_dir / "Step3L_molfile_to_params.py")
    def step_prepare_ligand(self)   -> PrepareLigand:
        return PrepareLigand(self.config, self.steps_dir / "Step4L_mk_prepare_ligand.py")

    # Enzyme
    def step_clean_pdb(self, raw_pdb: Path) -> CleanPDB:
        return CleanPDB(self.config, self.steps_dir / "Step1E_clean_pdb.py", raw_pdb)
    def step_relax(self)            -> EnzymeRelaxation:
        return EnzymeRelaxation(self.config, self.steps_dir / "Step2E_Enzyme_Relaxation.py")
    def step_prepare_receptor(self) -> PrepareReceptor:
        return PrepareReceptor(self.config, self.steps_dir / "Step3E_mk_prepare_receptor.py")
    def step_binding_site(self)     -> BindingSitePrediction:
        return BindingSitePrediction(self.config)

    # Docking
    def step_docking_config(self, center=None) -> DockingConfigCreator:
        return DockingConfigCreator(self.config, center)
    def step_vina(self)             -> VinaDocking: return VinaDocking(self.config)

    # Energy
    def step_pose_extraction(self)  -> PoseExtraction: return PoseExtraction(self.config)
    def step_mapping(self, pose_dir: Path) -> LigandMapping:
        return LigandMapping(self.config, pose_dir)
    def step_complex(self, pose_dir: Path) -> ComplexAssembly:
        return ComplexAssembly(self.config, pose_dir)
    def step_energy(self, pose_dir: Path, index="1") -> EnergyCalculation:
        return EnergyCalculation(
            self.config, pose_dir,
            self.steps_dir / "Step3dE_Relaxation_energies_obtention.py", index,
        )

    # ── Internal helpers ──────────────────────────────────────────────────

    def _banner(self) -> None:
        print("=" * 60)
        print("   ENERGY PREDICTION PIPELINE")
        print(f"   Ligand  : {self.config.ligand_name or '(not set)'}")
        print(f"   Enzyme  : {self.config.enzyme_code or '(not set)'}")
        print(f"   Base dir: {self.config.base_dir}")
        print("=" * 60)

    def _section(self, title: str) -> None:
        self.logger.info("")
        self.logger.info("╔═  %s", title)

    def _done(self, ok: bool) -> None:
        msg = "╚═  OK" if ok else "╚═  FAILED"
        self.logger.info(msg)
