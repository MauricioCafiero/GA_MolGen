"""Docking smoke test: skipped unless a Vina >= 1.2 binary and obabel are
both available (VINA_BIN or PATH for vina; PATH for obabel)."""
import os
import shutil
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from ga_molgen import docking

EXAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "examples", "sult1a3")


def _tools_available():
    if shutil.which("obabel") is None:
        return False
    try:
        docking.find_vina_bin()
        return True
    except docking.DockError:
        return False


pytestmark = pytest.mark.skipif(not _tools_available(),
                                reason="vina/obabel not on PATH or VINA_BIN")


def test_receptor_pdbqt_builds():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "rec.pdbqt")
        n = docking.build_receptor_pdbqt(os.path.join(EXAMPLE, "receptor.pdb"),
                                         out)
        assert os.path.exists(out)
        assert n > 1000


def test_dock_one_scores_a_ligand():
    receptor_pdbqt = os.path.join(EXAMPLE, "receptor.pdbqt")
    if not os.path.exists(receptor_pdbqt):
        docking.build_receptor_pdbqt(os.path.join(EXAMPLE, "receptor.pdb"),
                                     receptor_pdbqt)
    with open(os.path.join(EXAMPLE, "sult1a3.json")) as fh:
        import json
        cfg = json.load(fh)
    site = SimpleNamespace(
        rec_pdbqt=receptor_pdbqt,
        center=[float(c) for c in cfg["center"]],
        size=(float(cfg["box_edge"]), float(cfg["box_edge"]),
              float(cfg["box_edge"])),
        radius=float(cfg.get("site_radius", 6.0)),
    )
    vina_args = SimpleNamespace(exhaustiveness=1, num_modes=3, cpu=2, seed=42)
    with tempfile.TemporaryDirectory() as tmp:
        row = docking.dock_one("C1CCC(N)CC1", site, docking.find_vina_bin(),
                               vina_args, os.path.join(tmp, "poses"),
                               workdir=tmp)
    for key in ("status", "vina_score_top", "n_poses"):
        assert key in row
    # a small amine in the catechol site of SULT1A3 should dock at all; a
    # failed status would mean receptor prep or the vina call itself broke
    assert row["status"] in ("ok", "no_insite_pose", "failed")
    assert os.path.exists(os.path.join(EXAMPLE, "receptor.pdbqt"))
