#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""根据几何距离和成键信息确定 Fe 的配位环境。

按几何距离识别 π 配位簇。双原子簇计为一个 π 配位点，较大的簇按
成键关系分组，每组计为一个 π 配位点。其余近邻计入 σ 配位数。
有效总配位数为 σ 配位数与 π 配位点数之和。
"""

import os
import json
import pandas as pd
from itertools import combinations
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import rdMolTransforms

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# ============================================================
# 用户配置
# ============================================================

MOL_DIR = PROJECT_ROOT / "dataset/mb-dataset-latest-20251216/Struct_Data_V2_mol"
OUTPUT_DIR = "Fe_coordination_geometry_vFinal4"

R1_JSON = PROJECT_ROOT / "dataset/mb-dataset/feature_ref_data/pyykko_r1_2009.json"
OUTPUT_CSV = "fe_coordination_geometry_vFinal4.csv"

# 距离参数（可根据体系微调）
CUTOFF_GENERAL = 1.32      # Fe–非金属
CUTOFF_METAL = 1.12        # Fe–金属（Fe–Ni / Fe–Fe）

MAX_CC_DIST = 1.65         # π cluster 内原子最大距离 (Å)
MAX_FE_DIST_SPREAD = 0.35  # π cluster 内 Fe–X 距离离散度 (Å)
MIN_PI_ATOMS = 2

with open(R1_JSON) as f:
    R1 = json.load(f)

# 所有金属元素（用于 π / σ 分流）
METALS = {
    "Li","Be","Na","Mg","Al","K","Ca","Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
    "Ga","Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd",
    "In","Sn","Cs","Ba","La","Ce","Pr","Nd","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu",
    "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg"
}

# ============================================================
# 工具函数
# ============================================================

def bond_cutoff(elem1, elem2):
    """
    返回 Fe–X 的距离 cutoff
    - Fe–金属：1.12 × (r1+r2)
    - Fe–非金属：1.32 × (r1+r2)
    """
    if elem1 not in R1 or elem2 not in R1:
        return None
    factor = CUTOFF_METAL if (elem1 in METALS and elem2 in METALS) else CUTOFF_GENERAL
    return factor * (R1[elem1] + R1[elem2]) / 100.0

def dist(conf, i, j):
    """几何距离"""
    return rdMolTransforms.GetBondLength(conf, i, j)

def is_bonded(mol, i, j):
    """mol 中 i 和 j 是否存在直接键（RDKit bond）"""
    return mol.GetBondBetweenAtoms(int(i), int(j)) is not None

def bond_order(mol, i, j):
    """返回 i-j 键级（无键则 0）"""
    b = mol.GetBondBetweenAtoms(int(i), int(j))
    if b is None:
        return 0.0
    # RDKit: SINGLE=1, DOUBLE=2, AROMATIC=1.5
    return float(b.GetBondTypeAsDouble())

def best_bonded_pairing_for_cluster(mol, conf, cluster_atoms):
    """将 π 配位簇中的原子按直接成键关系分组。

    回溯搜索允许至多一个未配对原子。依次优先选择配对数最多、总键级
    最高、总键长最短的方案。若无可行方案，每个原子单独成组。
    返回各组的原子索引列表。
    """
    atoms = sorted(cluster_atoms)
    n = len(atoms)

    # 预先列出可用边（成键对）
    bonded_edges = {}
    for i, j in combinations(atoms, 2):
        if is_bonded(mol, i, j):
            bonded_edges.setdefault(i, []).append(j)
            bonded_edges.setdefault(j, []).append(i)

    best_solution = None
    best_score = None  # (num_pairs, total_bond_order, -total_bond_len)

    def rec(remaining, pairs, singles):
        nonlocal best_solution, best_score

        if not remaining:
            # 计算评分
            num_pairs = len(pairs)
            total_order = 0.0
            total_len = 0.0
            for a, b in pairs:
                total_order += bond_order(mol, a, b)
                total_len += dist(conf, a, b)
            score = (num_pairs, total_order, -total_len)

            if best_score is None or score > best_score:
                best_score = score
                best_solution = (pairs[:], singles[:])
            return

        # 从索引最小的剩余原子开始配对。
        a = min(remaining)
        rem2 = set(remaining)
        rem2.remove(a)

        # 优先遍历短键，键长相同时优先遍历高键级的键。
        partners = [b for b in bonded_edges.get(a, []) if b in rem2]
        partners.sort(key=lambda b: (dist(conf, a, b), -bond_order(mol, a, b)))

        for b in partners:
            rem3 = set(rem2)
            rem3.remove(b)
            pairs.append((a, b))
            rec(rem3, pairs, singles)
            pairs.pop()

        # 尝试将当前原子作为唯一的未配对原子。
        if len(singles) == 0:
            singles.append(a)
            rec(rem2, pairs, singles)
            singles.pop()

    rec(set(atoms), [], [])

    if best_solution is None:
        return [[i] for i in atoms]

    pairs, singles = best_solution

    groups = [[a, b] for (a, b) in pairs] + [[s] for s in singles]

    for g in groups:
        if len(g) == 2 and not is_bonded(mol, g[0], g[1]):
            return [[i] for i in atoms]

    return groups

def get_coordination_info_v2(fname):
    records = []
    mol = Chem.MolFromMolFile(fname, removeHs=False, sanitize=False)

    if mol is None:
        assert 0

    conf = mol.GetConformer()

    # 每个 π 配位簇只归属于一个 Fe 中心。
    global_pi_atoms = set()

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

            cutoff = bond_cutoff("Fe", atom.GetSymbol())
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
            if dist(conf, i, j) <= MAX_CC_DIST:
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
            if len(cluster) >= MIN_PI_ATOMS:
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
            if max(fe_dists) - min(fe_dists) > MAX_FE_DIST_SPREAD:
                continue

            eta = len(cluster)
            pi_order_total = (eta + 1) // 2   # 母簇的 π 阶数为 ⌈η/2⌉。

            if eta > 2:
                groups = best_bonded_pairing_for_cluster(mol, conf, cluster)

                for g in groups:
                    fe_d = [dist(conf, fe_idx0, x) for x in g]
                    pi_ligands.append({
                        "type": "pi",
                        "eta": len(g),             # 1 或 2
                        "pi_order": 1,             # 每组作为一个配位点
                        "atoms": [x + 1 for x in sorted(g)],
                        "distance_A": round(sum(fe_d) / len(fe_d), 3),
                        "parent_eta": eta,
                        "parent_pi_order": pi_order_total
                    })
            else:
                # 双原子簇整体构成一个 π 配位点。
                pi_order = 1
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

        # 按实际分组后的 π 配位点数计算有效配位数。
        effective_pi_CN = sum(l["pi_order"] for l in pi_ligands)
        effective_total_CN = sigma_CN + effective_pi_CN

        records.append({
            "file": fname,
            "fe_index": fe_idx,
            "sigma_CN": sigma_CN,
            "effective_pi_CN": effective_pi_CN,
            "effective_total_CN": effective_total_CN,
            "sigma_neighbors": sigma_neighbors,
            "pi_ligands": pi_ligands
        })

    return records
