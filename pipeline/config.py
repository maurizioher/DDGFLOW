"""
ENERGY PREDICTION PIPELINE — Configuration
Author: Maurizio Hernández Díaz  |  OOP refactor 2026
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import json


@dataclass
class PipelineConfig:
    """
    Centralises every path, parameter and external-tool reference
    used across the pipeline.  Pass one instance to every Step.
    """

    # ── Project identifiers ──────────────────────────────────────────────
    ligand_name: str = ""          # e.g.  "BHET"
    enzyme_code: str = ""          # e.g.  "1CUS"
    smiles:      str = ""          # SMILES string for ligand
    chain_id:    str = "A"         # PDB chain to keep during cleaning




    # ── Directory layout ─────────────────────────────────────────────────
    base_dir:   Path = field(default_factory=lambda: Path(".").resolve())

    # ── PyRosetta relaxation ─────────────────────────────────────────────
    n_relax_structs: int = 10
    relax_cycles:    int = 3
    n_workers_relax: int = 2 # Number of paralel relaxations

    # ── Docking (Vina) ────────────────────────────────────────────────────
    box_size:        tuple = (20.0, 20.0, 20.0)
    exhaustiveness:  int   = 8
    energy_range:    int   = 3
    n_poses:         int   = 9      # number of docking poses to analyse

    # ── External executables (absolute or relative to CWD) ───────────────
    vina_exe:   str = "./vina"
    p2rank_exe: str = "./p2rank_2.5/prank"

     # ── Mutant fields ────────────────────────────────────────────────────────
    wt_seqid:       str = ""   # WT sequence ID (for mutant runs)
    mut_seqid:      str = ""   # Mutant sequence ID
    mutation_code:  str = ""   # e.g. "A150L"
    ligand_res_name: str = ""  # 3-letter ligand name in PDB (e.g. "BHE")

    # ── Derived paths (read-only properties) ─────────────────────────────
    @property
    def input_files_dir(self) -> Path:
        return self.base_dir / "Input_files"

    @property
    def outputs_dir(self) -> Path:
        return self.base_dir / "Outputs"

    @property
    def pipeline_steps_dir(self) -> Path:
        return self.base_dir / "Pipeline_steps"

    # Ligand
    @property
    def ligand_dir(self) -> Path:
        return self.input_files_dir / f"Ligand_{self.ligand_name}"

    @property
    def ligand_sdf(self) -> Path:
        return self.ligand_dir / f"{self.ligand_name}.sdf"

    @property
    def ligand_mol2(self) -> Path:
        return self.ligand_dir / f"{self.ligand_name}.mol2"

    @property
    def ligand_params(self) -> Path:
        return self.ligand_dir / f"{self.ligand_name}.params"

    @property
    def ligand_params_pdb(self) -> Path:
        return self.ligand_dir / f"{self.ligand_name}_0001.pdb"

    # Enzyme — cleaned
    @property
    def enzyme_cleaned_dir(self) -> Path:
        return self.input_files_dir / f"{self.enzyme_code}_cleaned"

    @property
    def enzyme_dir(self) -> Path:
        """Alias of enzyme_cleaned_dir for convenience."""
        return self.enzyme_cleaned_dir

    @property
    def enzyme_cleaned_pdb(self) -> Path:
        return self.enzyme_cleaned_dir / f"{self.enzyme_code}_cleaned.pdb"

    # Enzyme — relaxation
    @property
    def relax_root(self) -> Path:
        return self.enzyme_cleaned_dir / f"Relax_results_{self.enzyme_code}"

    @property
    def best_model_pdb(self) -> Path:
        return self.relax_root / "Best_Model" / f"{self.enzyme_code}_cleaned_BEST.pdb"

    # Docking
    @property
    def docking_dir(self) -> Path:
        return self.input_files_dir / f"Docking_{self.enzyme_code}"

    @property
    def enzyme_pdbqt(self) -> Path:
        return self.docking_dir / f"{self.enzyme_code}.pdbqt"

    @property
    def ligand_pdbqt(self) -> Path:
        return self.docking_dir / f"{self.ligand_name}.pdbqt"

    @property
    def docking_config_txt(self) -> Path:
        return self.docking_dir / f"{self.enzyme_code}_conf.txt"

    @property
    def p2rank_results_dir(self) -> Path:
        return self.docking_dir / "P2rank_results"

    # Results
    @property
    def results_dir(self) -> Path:
        return self.outputs_dir / f"{self.enzyme_code}_{self.ligand_name}_results"
    
     # ── Mutant derived paths ─────────────────────────────────────────────────
    @property
    def wt_complex_pdb(self) -> Path:
        """Best pose Complex.pdb of the WT run — input for mutants."""
        return (self.outputs_dir
                / f"{self.wt_seqid}_{self.ligand_name}_results"
                / "pose1" / "Complex.pdb")

    @property
    def wt_mapped_ligand(self) -> Path:
        return (self.outputs_dir
                / f"{self.wt_seqid}_{self.ligand_name}_results"
                / "pose1" / f"Mapped_pose1.pdb")

    @property
    def wt_energy_csv(self) -> Path:
        return (self.outputs_dir
                / f"{self.wt_seqid}_{self.ligand_name}_results"
                / f"DG_{self.wt_seqid}.csv")

    @property
    def mutant_dir(self) -> Path:
        return (self.outputs_dir
                / f"{self.wt_seqid}_{self.ligand_name}_results"
                / f"mutant_{self.mutation_code}")
    


    # ── Serialisation ─────────────────────────────────────────────────────
    def to_json(self, path: Path | None = None) -> str:
        data = {k: str(v) if isinstance(v, Path) else v
                for k, v in self.__dict__.items()}
        s = json.dumps(data, indent=2)
        if path:
            Path(path).write_text(s)
        return s

    @classmethod
    def from_json(cls, path: Path) -> "PipelineConfig":
        raw = json.loads(Path(path).read_text())
        raw["base_dir"] = Path(raw["base_dir"])
        raw["box_size"] = tuple(raw["box_size"])
        return cls(**raw)

    def __post_init__(self):
        self.base_dir = Path(self.base_dir)
