"""Fragment a seed set into the GA's two vocabularies.

  scaffold     Bemis-Murcko scaffold of a seed molecule: the ring systems the
               GA hangs substituents on.
  substituent  BRICS fragment with EXACTLY ONE attachment point and at most
               --max-sub-heavy heavy atoms: a group that can be hung off a
               ring without re-deriving valence rules. The dummy atom `[1*]`
               (BRICS labels cut points by bond type) is normalised to a bare
               `[*]`; the label is dropped, but the ATOM is kept -- it is the
               record of where BRICS cut the bond, and the GA bonds the
               scaffold to the dummy's neighbour. Substituents seen fewer
               than --min-count times are dropped.

Each input CSV only needs a `smiles` column.
"""
from __future__ import annotations

import argparse
import csv
import os
from collections import Counter

from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

FRAGMENT_FIELDS = ["kind", "smiles", "heavy_atoms", "count"]
# the GA loads scaffolds and substituents commonest-first, up to these caps
MAX_SCAFFOLDS = 200
MAX_SUBS_VOCAB = 200


def read_smiles_column(path):
    """`smiles` column of a CSV, as a list (rows without one are skipped)."""
    out = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            smi = (row.get("smiles") or "").strip()
            if smi:
                out.append(smi)
    return out


class FragmentLibrary:
    """The GA's vocabulary: N scaffolds and M substituents, commonest first."""

    def __init__(self, scaffolds, subs):
        self.scaffolds = list(scaffolds)
        self.subs = list(subs)
        # per scaffold, the ring-atom indices that still carry an implicit H:
        # the positions a substituent can attach at. Symmetric positions are
        # NOT deduplicated -- an identical molecule reached twice is free,
        # because fitness is cached by canonical SMILES.
        self.points = []
        for smi in self.scaffolds:
            mol = Chem.MolFromSmiles(smi)
            self.points.append(
                [a.GetIdx() for a in mol.GetAtoms()
                 if a.IsInRing() and a.GetTotalNumHs() > 0]
                if mol is not None else [])

    @property
    def n_usable_scaffolds(self):
        """Scaffolds that carry at least one attachable position."""
        return sum(1 for p in self.points if p)

    @classmethod
    def load(cls, path, max_scaffolds=MAX_SCAFFOLDS, max_subs=MAX_SUBS_VOCAB):
        """A fragments.csv as written by fragment_seeds_to_csv(), capped.

        The cap keeps the tail of singletons out: a vocabulary of thousands
        with a few hundred docking evaluations just means nothing is ever
        revisited, and a GA that never revisits is a random search."""
        scaffolds, subs = [], []
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                mol = Chem.MolFromSmiles(row["smiles"])
                if mol is None:
                    continue
                if row["kind"] == "scaffold":
                    if (len(scaffolds) < max_scaffolds
                            and any(a.GetTotalNumHs() > 0 and a.IsInRing()
                                    for a in mol.GetAtoms())):
                        scaffolds.append(row["smiles"])
                elif row["kind"] == "substituent":
                    if (len(subs) < max_subs
                            and sum(1 for a in mol.GetAtoms()
                                    if a.GetAtomicNum() == 0) == 1):
                        subs.append(row["smiles"])
        if not scaffolds or not subs:
            raise ValueError(f"{path}: need both scaffolds and substituents "
                             f"(got {len(scaffolds)}/{len(subs)})")
        return cls(scaffolds, subs)


def normalise_fragment(smiles):
    """BRICS fragment -> (SMILES with one bare `[*]` at the attachment point,
    number of attachment points, heavy atoms excluding the dummy)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, 0, 0
    dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    for a in dummies:
        a.SetIsotope(0)
        a.SetAtomMapNum(0)
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        return None, 0, 0
    heavy = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 0)
    if heavy == 0:
        return None, 0, 0
    return Chem.MolToSmiles(mol), len(dummies), heavy


def fragment_seeds(smiles_list, max_sub_heavy=10.0, min_count=2):
    """One seed set -> ({scaffold SMILES: count}, {substituent SMILES: count}).

    `min_count` is applied to substituents here; scaffolds are all kept, so a
    rare seed scaffold is still searchable."""
    scaffolds: Counter = Counter()
    substituents: Counter = Counter()
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        try:
            scaf = MurckoScaffold.GetScaffoldForMol(mol)
        except Exception:
            scaf = None
        # a scaffold with no ring is no use as something to substitute on
        if scaf is not None and scaf.GetNumAtoms() and scaf.GetRingInfo().NumRings():
            scaffolds[Chem.MolToSmiles(scaf)] += 1
        try:
            frags = BRICS.BRICSDecompose(mol, returnMols=False)
        except Exception:
            continue
        for frag in frags:
            frag_smi, n_dummies, heavy = normalise_fragment(frag)
            # one attachment point only: a 2-point linker cannot be hung off
            # a ring without deciding what fills the second valence
            if frag_smi is None or n_dummies != 1:
                continue
            if not (1 <= heavy <= max_sub_heavy):
                continue
            substituents[frag_smi] += 1
    return (dict(scaffolds),
            {s: c for s, c in substituents.items() if c >= min_count})


def fragment_seeds_to_csv(paths, out, max_sub_heavy=10, min_count=2,
                          max_scaffolds=MAX_SCAFFOLDS, max_subs=MAX_SUBS_VOCAB):
    """Fragment every CSV in `paths` (each needs a `smiles` column), merge the
    counts, and write ONE fragments.csv. Returns (FragmentLibrary,
    n_seed_molecules, n_fragment_rows)."""
    scaffolds: Counter = Counter()
    substituents: Counter = Counter()
    n_seed_molecules = 0
    for path in paths:
        smiles_list = read_smiles_column(path)
        n_seed_molecules += len(smiles_list)
        one_scaf, one_sub = fragment_seeds(smiles_list,
                                           max_sub_heavy=max_sub_heavy,
                                           # no prefilter: singletons stay in
                                           # the merged counter, and the
                                           # --min-count cut is applied over
                                           # the merged counts below
                                           min_count=1)
        scaffolds.update(one_scaf)
        substituents.update(one_sub)

    rows = []
    for kind, table in (("scaffold", scaffolds), ("substituent", substituents)):
        for smi, count in table.items():
            if kind == "substituent" and count < min_count:
                continue
            mol = Chem.MolFromSmiles(smi)
            heavy = (sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() > 0)
                     if mol else "")
            rows.append({"kind": kind, "smiles": smi, "heavy_atoms": heavy,
                         "count": count})
    rows.sort(key=lambda r: (r["kind"], -r["count"], r["smiles"]))

    os.makedirs(os.path.dirname(os.path.abspath(out)) or ".", exist_ok=True)
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FRAGMENT_FIELDS)
        w.writeheader()
        w.writerows(rows)

    lib = FragmentLibrary.load(out, max_scaffolds, max_subs)
    return lib, n_seed_molecules, len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Fragment seed molecules into scaffolds + substituents "
                    "for the genetic algorithm.")
    ap.add_argument("--seeds", action="append", required=True,
                    help="input CSV with a smiles column; repeat to pool sets")
    ap.add_argument("--out", default="fragments.csv")
    ap.add_argument("--max-sub-heavy", type=int, default=10,
                    help="largest substituent kept, in heavy atoms")
    ap.add_argument("--min-count", type=int, default=2,
                    help="drop substituents seen fewer than this many times "
                         "(default 2)")
    ap.add_argument("--max-scaffolds", type=int, default=MAX_SCAFFOLDS,
                    help="cap on scaffolds loaded into the GA vocabulary")
    ap.add_argument("--max-subs", type=int, default=MAX_SUBS_VOCAB,
                    help="cap on substituents loaded into the GA vocabulary")
    args = ap.parse_args(argv)

    lib, n_mols, n_rows = fragment_seeds_to_csv(
        args.seeds, args.out, max_sub_heavy=args.max_sub_heavy,
        min_count=args.min_count, max_scaffolds=args.max_scaffolds,
        max_subs=args.max_subs)
    print(f"seed molecules     : {n_mols}")
    print(f"fragment rows      : {n_rows} -> {args.out}")
    print(f"scaffolds in vocab : {lib.n_usable_scaffolds} usable "
          f"(of {len(lib.scaffolds)})")
    print(f"substituents       : {len(lib.subs)}")


if __name__ == "__main__":
    main()
