import os
import pyrosetta
from pyrosetta.rosetta.protocols.simple_moves import MutateResidue
from pyrosetta.rosetta.protocols.minimization_packing import PackRotamersMover, RotamerTrialsMover
# from pyrosetta.rosetta.protocols.simple_moves import RotamerTrialsMover
from pyrosetta.rosetta.core.pack.task import TaskFactory
from pyrosetta.rosetta.core.pack.task.operation import (
    InitializeFromCommandline,
    IncludeCurrent,
    NoRepackDisulfides,
    RestrictToRepacking,
    PreventRepackingRLT,
    OperateOnResidueSubset,
    )
from pyrosetta.rosetta.protocols.relax import FastRelax
from pyrosetta.rosetta.core.select.residue_selector import (
    ResidueNameSelector, 
    ResidueIndexSelector,
    NeighborhoodResidueSelector,     
    )
from pyrosetta.rosetta.protocols.ligand_docking import LigandDockProtocol
from pyrosetta.rosetta.core.kinematics import MoveMap
from pyrosetta.rosetta.core.pose import Pose
from pyrosetta.rosetta.core.scoring import(
    EMapVector, 
    ScoreType,
    # fa_atr, 
    # fa_rep,
    # fa_sol,
    # lk_ball,
    # lk_ball_iso,
    # fa_elec,
    # fa_elec_sc_sc,
    )
from pyrosetta.rosetta.core.scoring.hbonds import HBondSet, fill_hbond_set
# from pyrosetta.rosetta.core.scoring import get_fa_scorefxn
from pyrosetta import create_score_function
# from pyrosetta import *
# from pyrosetta.teaching import *

import numpy as np 
from typing import List, Any, Tuple, Dict

SEED = 164
DIST = 10.0

AA = [
    "ALA", "ARG", "ASN", "ASP", "CYS",
    "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO",
    "SER", "THR", "TRP", "TYR", "VAL"
]

extract_energies = {
    "VdW Atr": ScoreType.fa_atr, 
    "VdW Rep": ScoreType.fa_rep,
    "Sol Impl": ScoreType.fa_sol,
    "Sol Expl": ScoreType.lk_ball,
    "Iso Sol": ScoreType.lk_ball_iso,
    "Elec": ScoreType.fa_elec,
    "Elec Sc": ScoreType.fa_elec_sc_sc,
}

def get_neighbor_selector(res, dist=DIST):
    res_selector = ResidueNameSelector(res)
    nbr_selector = NeighborhoodResidueSelector()
    nbr_selector.set_distance(dist)
    nbr_selector.set_focus_selector(res_selector)
    nbr_selector.set_include_focus_in_subset(True)
    return nbr_selector

def get_task_factory():
    tf = TaskFactory()
    tf.push_back(InitializeFromCommandline())
    tf.push_back(IncludeCurrent())
    tf.push_back(NoRepackDisulfides())
    tf.push_back(RestrictToRepacking())
    return tf

def get_packer(tf, scorefxn):
    packer = PackRotamersMover()
    packer.task_factory(tf)
    packer.score_function(scorefxn)
    return packer

def get_mover(tf, scorefxn):
    mover = RotamerTrialsMover(scorefxn_in=scorefxn, factory_in=tf)
    return mover

def get_move_map(residue_ids=None):
    mm = MoveMap()
    if residue_ids:
        mm.set_bb(False)
        mm.set_chi(False)
        mm.set_jump(False)
        for i in residue_ids:
            mm.set_bb(i, True)
            mm.set_chi(i, True)
            mm.set_jump(i, True)
    else:
        mm.set_bb(True)
        mm.set_chi(True)
        mm.set_jump(True)
    return mm

def get_relax(scorefxn, mm, tf):
    relax = FastRelax(
        scorefxn_in=scorefxn, 
        standard_repeats=1, 
        script_file="MonomerDesign2019",
        )
    relax.cartesian(True)
    relax.set_task_factory(tf)
    relax.set_movemap(mm)
    relax.minimize_bond_angles(True)
    relax.minimize_bond_lengths(True)
    return relax

def get_hbonds_info(pose, hbonds):
    hbonds_info = {}
    for i, hbond in enumerate(hbonds):
        don_idx = hbond.don_res()
        acc_idx = hbond.acc_res()
        hbonds_info[i] = {
            "donor": f"{pose.residue(don_idx).name3()}{don_idx}",
            "acceptor": f"{pose.residue(acc_idx).name3()}{acc_idx}",
            "score": hbond.energy()
            }
    return hbonds_info

def get_Hbonds_ligand(pose, ligand_idx):
    hbond_set = HBondSet()
    fill_hbond_set(pose, False, hbond_set)
    pl_hbonds = []
    for hbond in hbond_set.hbonds():
        check = np.isin(np.array([hbond.don_res(), hbond.acc_res()]), [ligand_idx])
        if np.any(check): pl_hbonds.append(hbond)
    hbonds_info = get_hbonds_info(pose, pl_hbonds)
    return pl_hbonds, hbonds_info

def get_Hbonds_protein(pose, residue_idx):
    hbond_set = HBondSet()
    fill_hbond_set(pose, False, hbond_set)
    pp_hbonds = []
    for hbond in hbond_set.hbonds():
        check = np.isin(np.array([hbond.don_res(), hbond.acc_res()]), residue_idx)
        if np.all(check): pp_hbonds.append(hbond)
    hbonds_info = get_hbonds_info(pose, pp_hbonds)
    return pp_hbonds, hbonds_info


def get_interaction_score(scorefxn, pose, test_residues_idx, ligand_residue_idx):
    ligand = pose.residue(ligand_residue_idx)
    interaction_energies = {}
    for res_idx in test_residues_idx:
        emap = EMapVector()
        res = pose.residue(res_idx)
        scorefxn.eval_ci_2b(res, ligand, pose, emap)
        interaction_energies[f"{res.name3()}{res_idx}"] = {i:emap[v] for i, v in extract_energies.items()}
    return interaction_energies

def do_docking(pose):
    docking = LigandDockProtocol()
    docking.apply(pose)
    return pose

def get_dE(scorefxn, pose, ligand_idx):
    complex_energy = scorefxn.score(pose)

    ligand = Pose()
    ligand.append_residue_by_jump(pose.residue(ligand_idx), ligand.total_residue())
    ligand_energy = scorefxn(ligand)

    protein = pose.clone()
    protein.delete_residue_slow(ligand_idx)
    protein_energy = scorefxn(protein)
    
    return {
        "dE": complex_energy - (protein_energy + ligand_energy),
        "complexE": complex_energy,
        "proteinE": protein_energy,
        "ligandE": ligand_energy,  
    }

def get_saturation(pose, residue_idx):
    mutations = []
    for i in residue_idx:
        res = pose.residue(i).name3()
        for aa in AA:
            if res != aa: mutations.append(f"{res}{i}{aa}")
    return mutations

def get_mutation_dictionary(mutations: List) -> Dict:
    mutations_dict = {}

    for mutation in mutations:
        mutations_dict[mutation] = [{
            "original": mut[:3],
            "mutation": mut[-3:],
            "position": int(mut[3:-3])
        }for mut in mutation.split("-")]

    return mutations_dict

def get_residue_properties(res):
    res_prop = {}
    for i in range(1, res.natoms()+1):
        name = res.atom_name(i)
        element = res.atom_type(i).element()
        charge = res.atomic_charge(i)
        xyz = res.atom(i).xyz()    
        res_prop[name] = {
            "element": element, 
            "charge": charge,
            "xyz": [xyz.x, xyz.y, xyz.z],
            }
    return res_prop


class Rostit:
    def __init__(
            self, 
            file_name: str, 
            ligand_params: List = None,
            ligand_name: str = None
            ) -> None:

        self.file_name = file_name
        self.ligand_params = ligand_params
        self.ligand_name = ligand_name

    def prepare(self, scoring_fnx: str = "ref2015_cart.wts",  dist: float=DIST) -> None:
        flags = f"-constant_seed -jran {SEED}"
        if self.ligand_params:
            flags += f" -extra_res_fa {" ".join(self.ligand_params)}"
        pyrosetta.init(flags)

        self.pose = pyrosetta.pose_from_pdb(self.file_name)
        self.sequence3 = [self.pose.residue(i).name3() for i in range(1, self.pose.total_residue()+1)]
        self.ligand_idx = self.sequence3.index(self.ligand_name) + 1

        self.scorefxn = pyrosetta.create_score_function(scoring_fnx)
        initial_score = self.scorefxn.score(self.pose)

        self.tf = get_task_factory()
        self.packer = get_packer(self.tf, self.scorefxn)

        if self.ligand_name:
            self.selector = get_neighbor_selector(self.ligand_name, dist)
            self.residue_idx = self.selector.get_residues(self.pose)
        else: 
            self.selector = None
            self.residue_idx = [i for i in range(self.pose.total_residues())]

        self.mover = get_mover(self.tf, self.scorefxn)
        self.mm = get_move_map(self.residue_idx)
        self.relax = get_relax(self.scorefxn, self.mm, self.tf)

    def repack_and_minimize(self, pose=None) -> Tuple[Pose, float]:
        if isinstance(pose, type(None)): pose = self.pose
        self.packer.apply(pose)
        self.mover.apply(pose)
        self.relax.apply(pose)
        score = self.scorefxn(pose)
        return pose, score
    
    def add_prevent_repacking(self, residue_idx: int) -> None:
        locked = ResidueIndexSelector(residue_idx)
        prevent_repacking = OperateOnResidueSubset(PreventRepackingRLT(), locked)
        self.tf.push_back(prevent_repacking)

    def do_mutation(self, pos: int, aa: str, pose: Pose=None) -> Pose:
        print(f"Applyiing mutation {pos} to {aa}")
        if isinstance(pose, type(None)): pose = self.pose
        pose = pose.clone()
        mutator = MutateResidue(target=pos, new_res=aa)
        mutator.apply(pose)
        # pose, score = self.repack_and_minimize(pose=pose)
        return pose

    def get_Hbonds_ligand(self, pose: Pose=None, ligand_idx: int=None):
        if isinstance(pose, type(None)): pose = self.pose
        if isinstance(ligand_idx, type(None)): ligand_idx = self.ligand_idx
        return get_Hbonds_ligand(pose, ligand_idx)

    def get_Hbonds_protein(self, pose: Pose=None, residue_idx: int=None):
        if isinstance(pose, type(None)): pose = self.pose
        if isinstance(residue_idx, type(None)): residue_idx = self.residue_idx
        return get_Hbonds_protein(pose, residue_idx)
        
    def dump_pdb(self, out_file_name, pose=None) -> None:
        if isinstance(pose, type(None)): pose = self.pose
        pose.dump_pdb(out_file_name)

    def do_docking(self, pose: Pose=None):
        if isinstance(pose, type(None)): pose = self.pose
        return do_docking(pose)
    
    def get_dE(self, pose: Pose=None, ligand_idx: int=None):
        if isinstance(pose, type(None)): pose = self.pose
        if isinstance(ligand_idx, type(None)): ligand_idx = self.ligand_idx
        return get_dE(self.scorefxn, pose, ligand_idx)
    
    def get_interaction_score(self, pose=None, residue_idx=None, ligand_idx=None):
        if isinstance(pose, type(None)): pose = self.pose
        if isinstance(residue_idx, type(None)): residue_idx = self.residue_idx
        if isinstance(ligand_idx, type(None)): ligand_idx = self.ligand_idx
        return get_interaction_score(self.scorefxn, pose, residue_idx, ligand_idx)
    
    def one_mutation_run(self, pose: Pose=None, mutation: List[Dict]=None):
        if isinstance(pose, type(None)): pose = self.pose
        for mut in mutation:
            pose = self.do_mutation(
                pos = mut["position"], 
                aa = mut["mutation"],
                pose = pose)
        pose, score = self.repack_and_minimize(pose=pose)
        return pose, score
    
    def get_residues_properties(self, pose:Pose=None, residue_idx:List=None) -> Dict:
        if isinstance(pose, type(None)): pose = self.pose
        if isinstance(residue_idx, type(None)): residue_idx = self.residue_idx
        resiues_properties = {}
        for i in residue_idx:
            res = pose.residue(i)
            name = f"{res.name()}{i}"
            resiues_properties[name] = get_residue_properties(res)
        return resiues_properties

    def analyze(self, pose: Pose=None, residue_idx: List=None, ligand_idx: int=None) -> Dict:
        if isinstance(pose, type(None)): pose = self.pose
        if isinstance(residue_idx, type(None)): residue_idx = self.residue_idx
        if isinstance(ligand_idx, type(None)): ligand_idx = self.ligand_idx

        analisis_info = {}
        analisis_info["score"] = self.scorefxn.score(pose)
        analisis_info["PL-interaction"] = self.get_interaction_score(
            pose=pose,
            residue_idx=residue_idx,
            ligand_idx=ligand_idx,
        )
        pl_hbonds, pl_hbonds_info = self.get_Hbonds_ligand(
            pose=pose,
            ligand_idx=ligand_idx
            )
        analisis_info["PL-HBonds"] = pl_hbonds_info
        pp_hbonds, pp_hbonds_info = self.get_Hbonds_protein(
            pose=pose,
            residue_idx=residue_idx,
        )
        analisis_info["PP-HBonds"] = pp_hbonds_info
        analisis_info["dE"] = self.get_dE(pose=pose,ligand_idx=ligand_idx)

        return analisis_info
    
    
    
# # pip install pyscf 
# # pip install git+https://github.com/pyscf/semiempirical
# from pyscf import gto, scf, dft 
# from pyscf.semiempirical import am1
# from rdkit import Chem
# from pyscf.geomopt.geometric_solver import optimize
# from rdkit.Chem import rdGeometry
# from pyscf.data import nist

# HARTREE2KJMOL = nist.HARTREE2J * nist.AVOGADRO / 1000.0


# conv_params = {  # They are default settings
#     'convergence_energy': 1e-6,  # Eh
#     'convergence_grms': 3e-4,    # Eh/Bohr
#     'convergence_gmax': 4.5e-4,  # Eh/Bohr
#     'convergence_drms': 1.2e-3,  # Angstrom
#     'convergence_dmax': 1.8e-3,  # Angstrom
# }

# def optimize_ligand(
#     filename: str, 
#     basename: str | None = None , 
#     out_filename: str | None = None , 
#     level_of_tehory: str = "AM1",
#     charge :int|None=None,
#     multiplicity :int = 1,
#     basis: str = "def2-svpd",
#     xc: str = "b3lyp",
#     maxsteps: int = 100,
#     density_fit: bool = True,
#     ncores: int = 1,
#     ):
    
#     if basename is None: basename = filename[:-4]
#     if out_filename is None: out_filename = basename + "_opt.sdf"
         
#     from pyscf import lib
#     lib.num_threads(ncores)
    
#     supplier = Chem.SupplierFromFilename(filename, removeHs=False)
#     for rdkit_mol in supplier:
#         print(rdkit_mol)
#     conformer = rdkit_mol.GetConformer(0)
#     atoms = [a.GetSymbol() for a in rdkit_mol.GetAtoms()]
    
#     if charge is None:
#         charge = sum([a.GetFormalCharge() for a in rdkit_mol.GetAtoms()])
#     else:
#         charge = 0
        
#     positions = conformer.GetPositions()
    
#     atoms_gto = [[a, tuple(map(float, coor))] for a, coor in zip(atoms, positions)]
#     atoms_gto = '''O 0 0 0; H  0 1 0; H 0 0 1'''
#     gto_mol = gto.Mole(
#         atom=atoms_gto, 
#         charge=charge,
#         multiplicity=multiplicity,
#         verbose = 4,
#         max_memory = 1500,
#     )
    
#     if level_of_tehory == "DFT":
#         gto_mol.basis = basis 
    
#     gto_mol.build()
    
#     if level_of_tehory == "DFT":
#         mf = dft.RKS(
#             gto_mol,
#             xc=xc,
#         )
#         mf.grids.level = 2
#         if density_fit:
#             mf = mf.density_fit(auxbasis="def2-svp-jkfit")
        
#     elif level_of_tehory == "AM1":
#         mf = am1.RAM1(
#             gto_mol
#         )
#         mf.build()
        
#     mf.run()
#     e = mf.e_tot * HARTREE2KJMOL
    
#     print(e)
    
#     # xyz_file = open(f"{basename}_traj.xyz", "wt")
    
#     # def cb(envs):                
#     #     cb_mol = envs.get("mol")
#     #     step = envs.get("self").cycle
#     #     e = envs.get("energy")
#     #     xyz = cb_mol.tostring(format="xyz")
#     #     xyz = xyz.replace("XYZ from PySCF", f"GeomeTRIC Optimization Step {step}  E (kJ/mol) = {e * HARTREE2KJMOL}")
#     #     xyz_file.write(xyz + "\n")
#     #     xyz_file.flush()
#     #     # step += 1
        
#     # mol_opt = optimize(
#     #     method=mf,
#     #     maxsteps=maxsteps,
#     #     # callback=cb,
#     #     conv_params = conv_params,
#     # )
    
#     # xyz_file.close()

#     # e = mf.e_tot
#     # with open(f"{basename}_opt.xyz", "wt") as f:
#     #     xyz = mol_opt.tostring(format="xyz")
#     #     xyz = xyz.replace("XYZ from PySCF", f"GeomeTRIC Optimization Final E  (kJ/mol) = {e * HARTREE2KJMOL}")
#     #     coors = [[float(c) for c in line.strip().split()[1:]] for line in xyz.split("\n")[2:]]        
#     #     f.write(xyz)
    
#     # for i, (x, y, z) in enumerate(coors):
#     #     conformer.SetAtomPosition(i, rdGeometry.Point3D(x, y, z))
        
#     # with Chem.SDWriter(out_filename) as W:
#     #     W.write(rdkit_mol, confId=conformer.GetId())


if __name__ == "__main__":
    import pickle

    def save_info(filename: str, data: Any) -> None:
        with open(filename, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    # optimize_ligand("BHET.sdf", level_of_tehory="DFT", maxsteps=100)


    # ligand_params = ["BHET.params"]

    # # rostit = Rostit(file_name="COMPLEX_BHET1.pdb", ligand_params=ligand_params, ligand_name="BHE")
    # rostit = Rostit(file_name="Mapped_pose.pdb", ligand_params=ligand_params, ligand_name="BHE")
    # rostit.prepare()
    # print(rostit.scorefxn(rostit.pose))

    # # rostit.dump_pdb("COMPLEX_BHET1-repack-nomin.pdb")
    # pose, score = rostit.repack_and_minimize()    
    
    # print(score)
    # rostit.dump_pdb("Mapped_pose_repacked.pdb")
    
    # # de = rostit.get_dE()
    
    # # print(de)
    