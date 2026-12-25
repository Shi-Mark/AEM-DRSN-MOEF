from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

DATA = Path(__file__).with_name("AEM_final_753_575_233.csv")
TARGETS = ("Conductivity (mS/cm)", "Swelling Ratio (%)", "Strain (%)")


@lru_cache(None)
def monomer(smiles):
    """只解析原文，规范化后的分组键不写回输入数据。"""
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("Missing SMILES")
    options = Chem.SmilesParserParams()
    options.parseName = False
    mol = Chem.MolFromSmiles(smiles, options)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError("Invalid SMILES")
    # 保留原模型的描述符和分组规则，仅在计算用副本上移除标记。
    mol = Chem.Mol(mol)
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)
        if atom.GetAtomicNum() == 0:
            atom.SetIsotope(0)
    desc = Descriptors.CalcMolDescriptors(mol, missingVal=np.nan)
    return Chem.MolToSmiles(mol), np.array(list(desc.values()), dtype=float)


def encode(data):
    features, groups = [], []
    for _, row in data.iterrows():
        composition = {}
        vector = 0
        for i in (1, 2, 3):
            ratio = row[f"Monomer {i} Ratio"]
            if pd.isna(ratio) or ratio == 0:
                continue
            if ratio < 0:
                raise ValueError("Negative monomer fraction")
            column = f"Monomer {i} SMILES"
            try:
                key, desc = monomer(row[column])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Row {row.name + 2}, {column}: {row[column]!r} ({exc})"
                ) from exc
            composition[key] = composition.get(key, 0) + ratio
            vector = vector + ratio * desc
        if not np.isclose(sum(composition.values()), 1):
            raise ValueError(f"Invalid composition at row {row.name + 2}")
        groups.append(str(sorted((k, round(v, 10)) for k, v in composition.items())))
        features.append(np.r_[row["T(K)"], row["IEC (meq/g)"], vector])
    x = np.asarray(features, dtype=float)
    x[np.abs(x) > 1e10] = np.nan
    return x, np.array(groups)
