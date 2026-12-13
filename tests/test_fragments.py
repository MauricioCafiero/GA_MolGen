"""Fragmentation tests: no external tools needed."""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ga_molgen import fragments as frag

# a small, unambiguous seed set: one bicyclic scaffold + catechol, whose BRICS
# decomposition is well known to produce ring fragments and side-chains
SEEDS = [
    "COc1ccc2c(c1)c(CC(=O)O)c(C)n2C(=O)c1ccc(Cl)cc1",   # a quinolinone
    "Oc1ccc(O)cc1",                                     # hydroquinone
    "Nc1ccccc1C(N)=O",                                  # benzamidine-ish amide
]


def _write_seeds(tmpdir):
    path = os.path.join(tmpdir, "seeds.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["smiles"])
        w.writeheader()
        for smi in SEEDS:
            w.writerow({"smiles": smi})
    return path


def test_fragment_seeds_produces_both_kinds(tmp_path):
    seeds = _write_seeds(str(tmp_path))
    out = os.path.join(str(tmp_path), "fragments.csv")
    # min_count=1: a 3-molecule set has no repeated fragments
    lib, n_mols, n_rows = frag.fragment_seeds_to_csv([seeds], out, min_count=1)
    rows = list(csv.DictReader(open(out)))
    kinds = {r["kind"] for r in rows}
    assert kinds == {"scaffold", "substituent"}
    assert n_mols == 3
    assert n_rows == len(rows)
    # the vocabulary can actually build from it
    assert lib.n_usable_scaffolds > 0
    assert len(lib.subs) > 0


def test_substituents_carry_exactly_one_dummy():
    scaf, sub = frag.fragment_seeds(SEEDS, min_count=1)
    assert sub, "expected at least one substituent"
    for smi in sub:
        mol = frag.Chem.MolFromSmiles(smi)
        dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        assert len(dummies) == 1, smi
        # no isotope or map remnant on the dummy: BRICS labels are dropped
        assert dummies[0].GetIsotope() == 0
        assert dummies[0].GetAtomMapNum() == 0


def test_min_count_drops_singletons():
    # one molecule only: every substituent appears exactly once
    scaf, sub = frag.fragment_seeds([SEEDS[0]], min_count=2)
    assert all(c >= 2 for c in sub.values())
    # and none at all under a stricter cutoff
    _, sub3 = frag.fragment_seeds([SEEDS[0]], min_count=1000)
    assert sub3 == {}


def test_load_rejects_bad_file(tmp_path):
    p = os.path.join(str(tmp_path), "bad.csv")
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "smiles", "heavy_atoms",
                                           "count"])
        w.writeheader()
        w.writerow({"kind": "scaffold", "smiles": "c1ccccc1",
                    "heavy_atoms": 6, "count": 1})
    try:
        frag.FragmentLibrary.load(p)
    except ValueError as exc:
        assert "need both" in str(exc)
    else:
        raise AssertionError("expected ValueError for scaffold-only file")
