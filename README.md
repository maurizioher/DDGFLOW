<div align="center">
  <img src="assets/logo.png" width="250" alt="ΔΔGFLOW Logo">
  
  <h1>ΔΔGFLOW</h1>
  <p><strong>Physics-based ΔΔG prediction pipeline for protein engineering</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.10-blue" alt="Python">
    <img src="https://img.shields.io/badge/License-Academic-orange" alt="License">
  </p>
</div>

---

## Overview

ΔΔGFLOW predicts changes in protein folding stability (ΔΔG_fold) and substrate binding affinity (ΔΔG_bind) upon mutation, integrating PyRosetta relaxation, AutoDock Vina docking, and P2Rank pocket detection.

**Two modes:**

- **Apo mode** — folding stability: `ΔΔG_fold = E(mutant) − E(WT)` on the unbound enzyme. No ligand required.
- **Complete mode** — binding affinity: full pipeline (enzyme and ligand) from PDB cleaning and SMILES ligand preparation through docking to ΔΔG decomposition.

<div align="center">
  <img src="assets/schema.png" width="800" alt="Pipeline Workflow">
</div>

---


## Repository Structure

```
ddgflow/
├── run_batch.py              # Batch orchestrator (apo + binding)
├── main.py                   # CLI for single runs
├── environment.yml           # Conda environment
├── pipeline/                 # OOP pipeline package
│   ├── __init__.py
│   ├── config.py             # PipelineConfig dataclass
│   ├── pipeline.py           # Pipeline orchestrator
│   ├── base.py               # Abstract base step
│   ├── exceptions.py         # Custom exceptions
│   └── steps/
│       ├── enzyme_steps.py   # PDB cleaning + relaxation
│       ├── ligand_steps.py   # SMILES → SDF → params
│       ├── docking_steps.py  # P2Rank + Vina
│       ├── energy_steps.py   # ΔG scoring
│       └── mutation_steps.py # Mutant ΔΔG scoring calculation
├── Pipeline_steps/           # Standalone worker scripts
│   ├── apo_ddg_worker.py     # Apo folding ΔΔG worker
│   ├── rostit_worker.py      # Holo binding ΔΔG worker
│   ├── amino_acids.py        # AA dictionaries
│   └── Step*.py              # Individual pipeline steps
├── rosetta_py/               # Bundled Rosetta Python utilities
└── rosetta_parser.py         # Rosetta output parser
```

## Installation

### 1. Clone and create environment

```bash
git clone https://github.com/<username>/ddgflow.git
cd ddgflow

conda env create -f environment.yml
conda activate ddgflow
```

### 2. Install pip dependencies

```bash
pip install meeko gemmi
```

### 3. Install PyRosetta

PyRosetta is free for academic use ([license info](https://www.pyrosetta.org/home/licensing-pyrosetta)).

```bash
pip install pyrosetta --find-links https://west.rosettacommons.org/pyrosetta/quarterly/release
```

### 4. External tools (binding mode only)

For the full binding pipeline:

- **AutoDock Vina** — [download](https://vina.scripps.edu/), place binary as `./vina`
- **P2Rank** — [download](https://github.com/rdk/p2rank), extract to `./p2rank_2.5/`

Not required for apo mode.

### 5. Verify installation:

### With the env activated, run the following command to check if  very import required works

```bash
conda activate ddgflow

python -c "
print('\n=== VERIFYING DEPENDENCIES ===')
checks = [
    ('pyrosetta',  'import pyrosetta'),
    ('rdkit',      'from rdkit import Chem; from rdkit.Chem import AllChem'),
    ('openbabel',  'from openbabel import openbabel'),
    ('meeko',      'from meeko import MoleculePreparation'),
    ('prody',      'from prody import parsePDB'),
    ('pandas',     'import pandas'),
    ('numpy',      'import numpy'),
    ('scipy',      'from scipy.stats import pearsonr'),
    ('tqdm',       'from tqdm import tqdm'),
    ('gemmi',      'import gemmi'),
    ('setuptools', 'import pkg_resources')
]

for name, stmt in checks:
    try:
        exec(stmt)
        print(f' [OK]   {name:12s}')
    except Exception as e:
        print(f' [FAIL] {name:12s} ({e})')

import shutil
print('\n=== CLI TOOLS ===')
for tool in ['obabel', 'java']:
    path = shutil.which(tool)
    if path:
        print(f' [OK]   {tool:12s} -> {path}')
    else:
        print(f' [FAIL] {tool:12s} -> Not in PATH')
print('==============================\n')"

```

## Usage

### Apo mode (folding stability)

```bash
conda activate ddgflow

python run_batch.py \
    --csv input.csv \
    --pdbs /path/to/structures/ \
    --n_workers_batch 1 \
    --n_workers_relax 4 \
    --nstruct 1 \
    --cycles 1 \
    --base_dir . \
    --report RESULTS.csv
```

### Input CSV format

| Column | Description |
|--------|-------------|
| `WT_SEQID` | Wild-type identifier (must match PDB filename) |
| `MUT_SEQID` | Mutant identifier |
| `SUBSTITUTION` | Mutation code(s): `A25R-F209I-N214P` |
| `Fasta_sequence_wild_type` | WT amino acid sequence |
| `Fasta_sequence_MUT` | Mutant amino acid sequence |

**Important:** PDB files must be named `<WT_SEQID>.pdb`.

### Binding mode

```bash
python run_batch.py \
    --csv input.csv \
    --pdbs /path/to/structures/ \
    --n_workers_batch 1 \
    --n_workers_relax 4 \
    --nstruct 3 \
    --cycles 3 \
    --base_dir . \
    --report RESULTS_binding.csv
```
**Important:!!!!!** 
The binding CSV additionally requires `ligand_name` and `SMILES` columns. As str!

## Output

| Column | Description |
|--------|-------------|
| `wt_seqid` | Wild-type identifier |
| `mutation` | Applied mutation(s) |
| `dG_WT` | Rosetta energy of the WT (REU) |
| `dG_Mutant` | Rosetta energy of the mutant (REU) |
| `ddG` | ΔΔG = E(mutant) − E(WT) |

### Sign convention

- **ΔΔG > 0** → destabilising mutation
- **ΔΔG < 0** → stabilising mutation

## System Requirements

- **RAM:** 8 GB minimum (`--n_workers_batch 1`)
- **OS:** Linux or macOS
- **Python:** 3.10

## Citation

```
Hernández Díaz, M. (2026). ΔΔGFLOW: A physics-based pipeline for predicting
folding stability and binding affinity changes upon mutation.
```

