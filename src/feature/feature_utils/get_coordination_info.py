#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fe 配位自动判定（纯几何）

核心思想：
- 不使用任何成键信息（mol / RDKit / OpenBabel）
- π 配位 = 几何 cluster
- σ 配位 = 剩余近邻
- π order = ceil(η / 2)
- effective_total_CN = sigma_CN + sum(pi_order)
"""

import json
from itertools import combinations
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

DEFAULT_R1_JSON = Path(__file__).resolve().parent / "pyykko_r1_2009.json"

# 距离参数（可根据体系微调）
CUTOFF_GENERAL = 1.32      # Fe–非金属
CUTOFF_METAL = 1.12        # Fe–金属（Fe–Ni / Fe–Fe）

MAX_CC_DIST = 1.65         # π cluster 内原子最大距离 (Å)
MAX_FE_DIST_SPREAD = 0.35  # π cluster 内 Fe–X 距离离散度 (Å)
MIN_PI_ATOMS = 2

# 所有金属元素（用于 π / σ 分流）
METALS = {
    "Li","Be","Na","Mg","Al","K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
    "Ga","Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd",
    "In","Sn","Cs","Ba","La","Ce","Pr","Nd","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
    "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg"
}

def load_r1_data(r1_json_path: Path | str | None = None):
    """加载 Pyykkö r1 半径表."""

    path = Path(r1_json_path) if r1_json_path else DEFAULT_R1_JSON
    with path.open() as f:
        return json.load(f)


def dist(conf, i, j):
    """几何距离"""
    return rdMolTransforms.GetBondLength(conf, i, j)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_R1_JSON_PATH = PROJECT_ROOT / "dataset/feature_ref_data/pyykko_r1_2009.json"

def get_coordination_info(
    xyz_path,
    *,
    r1_data=None,
    r1_json_path=None,
    cutoff_general=CUTOFF_GENERAL,
    cutoff_metal=CUTOFF_METAL,
    max_cc_dist=MAX_CC_DIST,
    max_fe_dist_spread=MAX_FE_DIST_SPREAD,
    min_pi_atoms=MIN_PI_ATOMS,
):
    """
    输入一个 xyz 文件，返回其中所有 Fe 配位中心的配位信息。

    返回值为列表，每个元素对应一个 Fe，包含 σ / π 配位及有效配位数。
    """

    r1_lookup = r1_data or load_r1_data(r1_json_path or DEFAULT_R1_JSON_PATH)

    def _bond_cutoff(elem1, elem2):
        if elem1 not in r1_lookup or elem2 not in r1_lookup:
            return None
        factor = cutoff_metal if (elem1 in METALS and elem2 in METALS) else cutoff_general
        return factor * (r1_lookup[elem1] + r1_lookup[elem2]) / 100.0

    mol = Chem.MolFromXYZFile(str(xyz_path))
    if mol is None:
        raise ValueError(f"无法读取 XYZ 文件：{xyz_path}")

    conf = mol.GetConformer()

    # 全分子级 π 占用（防止多 Fe 重复认领同一 π 体系）
    global_pi_atoms = set()
    records = []

    for fe in [a for a in mol.GetAtoms() if a.GetSymbol() == "Fe"]:
        fe_idx0 = fe.GetIdx()
        fe_idx = fe_idx0 + 1

        # ====================================================
        # 1️⃣ Fe 邻近原子全集（含金属）
        # ====================================================
        fe_close_atoms_all = []

        for atom in mol.GetAtoms():
            i = atom.GetIdx()
            if i == fe_idx0:
                continue

            cutoff = _bond_cutoff("Fe", atom.GetSymbol())
            if cutoff is None:
                continue

            if dist(conf, fe_idx0, i) <= cutoff:
                fe_close_atoms_all.append(i)

        # ====================================================
        # 2️⃣ π 候选：仅非金属
        # ====================================================
        pi_candidate_atoms = [
            i for i in fe_close_atoms_all
            if mol.GetAtomWithIdx(i).GetSymbol() not in METALS
        ]

        used_atoms = set()
        pi_ligands = []

        # ====================================================
        # 3️⃣ 构建纯几何 π 邻接图
        # ====================================================
        adjacency = {i: set() for i in pi_candidate_atoms}

        for i, j in combinations(pi_candidate_atoms, 2):
            if dist(conf, i, j) <= max_cc_dist:
                adjacency[i].add(j)
                adjacency[j].add(i)

        # ====================================================
        # 4️⃣ DFS 搜索几何 cluster
        # ====================================================
        visited = set()
        clusters = []

        for start in pi_candidate_atoms:
            if start in visited:
                continue
            stack = [start]
            cluster = set()
            while stack:
                i = stack.pop()
                if i in cluster:
                    continue
                cluster.add(i)
                visited.add(i)
                for j in adjacency[i]:
                    if j not in cluster:
                        stack.append(j)
            if len(cluster) >= min_pi_atoms:
                clusters.append(cluster)

        # ====================================================
        # 5️⃣ π 配位判定（最大 η 优先）
        # ====================================================
        clusters.sort(key=len, reverse=True)

        for cluster in clusters:
            # 同一 π 体系只能被一个 Fe 占用
            if any(i in used_atoms or i in global_pi_atoms for i in cluster):
                continue

            fe_dists = [dist(conf, fe_idx0, i) for i in cluster]

            # 排除假 π（距离离散度过大）
            if max(fe_dists) - min(fe_dists) > max_fe_dist_spread:
                continue

            eta = len(cluster)
            pi_order = (eta + 1) // 2   # ⌈η/2⌉

            pi_ligands.append({
                "type": "pi",
                "eta": eta,
                "pi_order": pi_order,
                "atoms": [i + 1 for i in sorted(cluster)],
                "distance_A": round(sum(fe_dists) / eta, 3)
            })

            used_atoms.update(cluster)
            global_pi_atoms.update(cluster)

        # ====================================================
        # 6️⃣ σ 配位（含金属）
        # ====================================================
        sigma_neighbors = []

        for i in fe_close_atoms_all:
            if i in used_atoms:
                continue
            sigma_neighbors.append({
                "atom_idx": i + 1,
                "element": mol.GetAtomWithIdx(i).GetSymbol(),
                "distance_A": round(dist(conf, fe_idx0, i), 3)
            })

        sigma_CN = len(sigma_neighbors)
        effective_pi_CN = sum(l["pi_order"] for l in pi_ligands)
        effective_total_CN = sigma_CN + effective_pi_CN

        records.append({
            "file": str(xyz_path),
            "fe_index": fe_idx,
            "sigma_CN": sigma_CN,
            "effective_pi_CN": effective_pi_CN,
            "effective_total_CN": effective_total_CN,
            "sigma_neighbors": sigma_neighbors,
            "pi_ligands": pi_ligands
        })

    return records


if __name__ == "__main__":
    # 示例：打印单个 xyz 的配位信息
    example_xyz = "examples/structures"
    for record in get_coordination_info(example_xyz):
        print(record)
