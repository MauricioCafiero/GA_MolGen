"""Pluggable fitness tests.

A fitness test is anything that can score a molecule, as long as it speaks
this module's one interface:

    class MyFitness(FitnessTest):
        name = "mine"
        columns = ["my_detail"]          # optional extra CSV columns

        def score(self, smiles):
            ...
            return {"fitness": -7.2, "my_detail": "..."}

`fitness` is a number compared by `min`, so LOWER IS BETTER (docking scores
already respect this convention); return `None` for a molecule that cannot
be used. Extra keys in the returned dict flow into the results CSV through
`columns`. `close()` releases anything the test holds and is called once at
the end of the run.

Two tests ship here:

  vina_docking  AutoDock Vina against a receptor and box (the default).
  random        a uniform random number -- runs with no external tools at
                all, so it works as a pipeline smoke test and as the
                template for a custom test.
"""
from __future__ import annotations

import os
import random
import tempfile
from types import SimpleNamespace

from . import docking


class FitnessTest:
    """Base class. Subclass `score()`; everything else is optional."""

    #: unique name this test is selected by on the command line
    name = "fitness"
    #: extra result-dict keys this test reports, in CSV column order
    columns: list = []

    def score(self, smiles: str) -> dict:
        raise NotImplementedError

    def close(self):
        pass


# ---------------------------------------------------------------------------

FITNESS_REGISTRY: dict = {}


def register(cls):
    """Class decorator: `@register class MyFitness(...)` makes it selectable
    by name on the command line."""
    if cls.name in FITNESS_REGISTRY:
        raise ValueError(f"fitness test named {cls.name!r} is already registered")
    FITNESS_REGISTRY[cls.name] = cls
    return cls


@register
class VinaDockingFitness(FitnessTest):
    """AutoDock Vina against a prepared receptor and box.

    Fitness is the IN-SITE pose score: a pose counts as in-site when its
    heavy-atom centroid lies within `site_radius` of the box centre, and a
    molecule whose best pose falls outside the pocket is unusable (`None`),
    because Vina's top-ranked score would reward exactly the sprawling-out
    artefact that a box and a site filter exist to exclude. Both the raw
    top-pose score and the in-site score are recorded either way.
    """

    name = "vina_docking"
    columns = ["vina_score_top", "vina_score_insite", "insite_centroid_dist",
               "ligand_efficiency", "n_poses", "n_poses_in_site", "status",
               "detail", "pose_sdf", "seconds"]

    def __init__(self, receptor_pdb, center, box_edge, site_radius=6.0,
                 exhaustiveness=8, num_modes=9, cpu=6, seed=42,
                 vina_bin=None, poses_dir=None, workdir=None):
        self.vina_bin = docking.find_vina_bin(vina_bin)
        docking.require("obabel")
        # the PDBQT is written next to the input PDB (kept across runs); an
        # input that is already .pdbqt or whose PDBQT exists is used as it stands
        base, ext = os.path.splitext(receptor_pdb)
        if ext == ".pdbqt":
            site_pdbqt = receptor_pdb
        else:
            site_pdbqt = base + ".pdbqt"
            if not os.path.exists(site_pdbqt):
                n = docking.build_receptor_pdbqt(receptor_pdb, site_pdbqt)
                print(f"receptor PDBQT built: {site_pdbqt} ({n} atoms)")
        receptor = SimpleNamespace(rec_pdbqt=site_pdbqt, center=list(center),
                                   size=(box_edge, box_edge, box_edge),
                                   radius=site_radius)
        self.receptor = receptor
        self.vina_args = SimpleNamespace(exhaustiveness=exhaustiveness,
                                         num_modes=num_modes, cpu=cpu, seed=seed)
        self.poses_dir = poses_dir or os.path.join(workdir or ".", "poses")
        self.workdir = workdir or tempfile.mkdtemp(prefix="ga_dock_")
        print(f"docking: box centre {receptor.center} edge {box_edge} A | "
              f"in-site radius {site_radius} A | exh {exhaustiveness} | "
              f"seed {seed} | cpu {cpu}")

    # every molecule goes through the same harness, so scores stay comparable

    def score(self, smiles):
        row = docking.dock_one(smiles, self.receptor, self.vina_bin,
                               self.vina_args, self.poses_dir, self.workdir)
        score = row.get("vina_score_insite") or None
        return {"fitness": float(score) if score else None,
                **{k: row.get(k, "") for k in self.columns}}


@register
class RandomFitness(FitnessTest):
    """A deterministic pseudo-random score in [-8.0, 0.0): no external tools,
    so it works where no Vina/obabel is installed. Runs of the same seed
    produce the same numbers, which makes it useful as a pipeline smoke test
    AND as a template for a real custom test.

    (Fitness is `min`-compared, so this "test" steers the GA nowhere; it is
    not a meaningful search.)
    """

    name = "random"
    columns = ["random_score"]

    def __init__(self, seed=42):
        self._rng = random.Random(seed)

    def score(self, smiles):
        value = self._rng.uniform(-8.0, 0.0)
        return {"fitness": round(value, 3), "random_score": f"{value:.3f}"}


def make_fitness(name, **kwargs):
    """Build a registered fitness test by name. Unknown names list what is
    available."""
    if name not in FITNESS_REGISTRY:
        raise ValueError(
            f"unknown fitness test {name!r}; have "
            f"{', '.join(sorted(FITNESS_REGISTRY))} -- or subclass "
            f"ga_molgen.fitness.FitnessTest and register your own")
    return FITNESS_REGISTRY[name](**kwargs)
