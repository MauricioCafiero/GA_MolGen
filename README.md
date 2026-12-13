# GA_MolGen

A genetic algorithm for molecular generation. Give it a seed set of molecules;
it cuts them into chemical building blocks, recombines those blocks into new
molecules, and breeds the molecules that measure best — until it has produced
a library of candidates worth a closer look.

What "measures best" is entirely up to you: every candidate is scored by a
pluggable fitness test behind a one-method Python interface
([your own test](#using-your-own-fitness-test) is ~20 lines of code). The
shipped test docks each candidate into a protein binding site with AutoDock
Vina, and is the default.

## How it works

**1. Fragmentation** (`python -m ga_molgen.cli fragment`). Every seed molecule is cut two ways:

- **Scaffolds** — the Bemis–Murcko ring systems of the seeds. These are the
  backbones the GA will build on.
- **Substituents** — BRICS fragments carrying exactly *one* attachment point,
  capped at a size you choose (default 10 heavy atoms) and de-duplicated
  (default: must be seen at least twice). Each substituent keeps the marker of
  where BRICS cut it, so later assembly bonds in exactly the right place
  rather than guessing.

**2. Evolution** (`python -m ga_molgen.cli ga`). A molecule's *genome* is one scaffold plus
up to three substituents at open ring positions. The GA assembles the genome
with RDKit and scores the assembled molecule through the fitness test.
Individuals are selected by tournament, paired by crossover (two parents on
the same scaffold mix their substituents per-position; parents on different
scaffolds exchange one substituent), and mutated by one of four operators —
swap the scaffold; add, remove or replace a substituent. Search runs over
several small island populations with elitism, which produces more distinct
molecules than a single converging population.

Generated molecules are constrained by a **molecule specification** — defaults
8–45 heavy atoms and ≤ 600 Da, small-molecule/drug-like. Override per run with
`--min-heavy-atoms`, `--max-heavy-atoms` and `--max-mw` — or widen it to
materials, peptides, whatever your task needs.

**3. Fitness.** The GA knows nothing about scoring: it consumes one number per
molecule, lower is better. Whatever the test does behind that number — docking,
a trained ML model, physics, a synthetic-property penalty — is invisible to the
search, and results are cached by canonical SMILES, so a molecule reached twice
is never scored twice. Every score is appended to the results CSV as it
happens; a killed run can be relaunched and resumes exactly where it stopped.

### The shipped fitness test: AutoDock Vina

The default test puts each candidate where a campaign would test it:

- SMILES → 3D conformer (RDKit ETKDG + MMFF) → PDBQT, via Open Babel
- receptor PDB → rigid PDBQT, via Open Babel
- AutoDock Vina (≥ 1.2) docks into a box you specify
- the top pose whose heavy-atom centroid falls within `site_radius` of the box
  centre becomes the fitness; both the raw top-pose score and the in-site score
  are always recorded, so the filter's effect is auditable

A molecule whose best pose falls outside the pocket is recorded but scored
unusable (fitness `None`), because a top-ranked score for a pose sprawling out
of the site is the one artefact a box and a site filter exist to exclude.

## Installation

Requirements: Python ≥ 3.10, **rdkit**, **openbabel** (the `obabel` CLI) and —
for the docking test only — an external AutoDock Vina ≥ 1.2 binary.

```sh
git clone https://github.com/MauricioCafiero/GA_MolGen
cd GA_MolGen
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # rdkit, openbabel-wheel, pytest
```

`openbabel-wheel` provides the `obabel` command. Install vina from conda-forge
(e.g. `mamba install -n my_env -c conda-forge vina`) or however you prefer, and
make it discoverable: either put it on `PATH` or point `VINA_BIN` at it:

```sh
export VINA_BIN=/path/to/vina
```

The `--fitness random` mode needs neither external binary (no vina, no
obabel), so with rdkit alone you can run the whole pipeline anywhere
(see [Custom fitness](#using-your-own-fitness-test)).

Test that everything is wired:

```sh
.venv/bin/pytest tests/          # docking test auto-skips if vina is absent
```

All commands below run from the repository root, in the usual form
`python -m ga_molgen.cli <fragment|ga> ...`.

## Quickstart: a worked example on SULT1A3

The `examples/sult1a3/` directory ships a complete example — the human
phenol sulfotransferase SULT1A3 (PDB `2A3R` chain A): 58 known binders as the
seed set, the prepared receptor as `receptor.pdb`, and a docking box centred
on the crystallographic dopamine (the catechol substrate site with the PAP
cofactor still in place — `sult1a3.json`).

```sh
# 1. fragment the seeds (--min-count 1: 58 seeds is a small set, so the
#    default "seen at least twice" would drop most of the vocabulary)
python -m ga_molgen.cli fragment --seeds examples/sult1a3/seeds.csv \
    --out fragments.csv --min-count 1

# 2. evolve against the receptor
python -m ga_molgen.cli ga --fragments fragments.csv --config examples/sult1a3/sult1a3.json \
    --islands 2 --pop 8 --gens 2 --cpu 4 --workdir out

# 3. look at the results
head out/ga_results.csv
```

A small run (2 islands × 8 molecules × 2 generations, exhaustiveness 8, 4
cores) docks **39 unique molecules in about 9 minutes** and lands its best at
**−10.24 kcal/mol** — a benzophenone scaffold carrying a tri-hydroxyphenyl
substituent, in the catechol site. The top of `out/ga_results.csv` at the same
settings:

```
mol_id,smiles,island,generation,n_atoms,fitness,vina_score_insite,...
mol00021,O=C(c1ccccc1)c1ccc(-c2cc(O)c(O)cc2O)cc1,1,2,23,-10.24,-10.24,...
mol00008,NCCc1ccc2c(=O)cc(-c3ccccc3-c3c[nH]c4ccc(O)cc34)oc2c1,1,0,30,-9.90,-9.90,...
mol00029,O=C(C=Cc1ccc(-c2ccc(F)cc2F)cc1)OCCCc1cccs1,2,1,27,-9.87,-9.87,...
```

The three best of that run, rendered in the catechol site next to the site's
crystallographic dopamine in magenta (ribbon lavender, pocket surface pale,
scores from the table above):

| best, −10.24 | 2nd, −9.90 | 3rd, −9.87 |
|:---:|:---:|:---:|
| ![best molecule, -10.24 kcal/mol](examples/sult1a3/figures/top1.png?v=3) | ![2nd, -9.90](examples/sult1a3/figures/top2.png?v=3) | ![3rd, -9.87](examples/sult1a3/figures/top3.png?v=3) |

All three overlaid on the same pocket, with the site's crystallographic
dopamine in magenta for comparison (`crystal_ligand.pdb`, coordinates from the
2A3R structure; the magenta sticks are a reference, not one of the generated
molecules):

![all three best overlaid in the site, crystallographic dopamine in magenta](examples/sult1a3/figures/site_overview.png?v=3)

Images made with [scripts/render_top_poses.py](scripts/render_top_poses.py)
and PyMOL:

```sh
pymol -cq scripts/render_top_poses.py -- \
    --results out/ga_results.csv --poses out/poses \
    --receptor examples/sult1a3/receptor.pdb \
    --crystal-ligand examples/sult1a3/crystal_ligand.pdb \
    --out out/figures
```

Production runs are the same shape, larger: `--islands 8 --pop 50 --gens 14`
is ~5,600 evaluations — about 14 hours of docking at this example's ~9 s per
molecule on 4 cores. Size the run to your patience.

Your own seeds only need a CSV with a `smiles` column; your own target needs
a receptor PDB and a box config JSON.

## Using your own target

Create a receptor config JSON (the format of `examples/sult1a3/sult1a3.json`):

```json
{
  "receptor_pdb": "receptor.pdb",
  "center": [50.536, 117.105, -1.369],
  "box_edge": 16.0,
  "site_radius": 6.0
}
```

`receptor_pdb` is resolved relative to the JSON file itself. `center` is in
Angstroms; `box_edge` is the cubic docking-box edge; `site_radius` is the
in-site pose-filter radius (default 6 Å). If you have no known binding site,
box your ligand's position from a co-crystal structure or a blind-docking run
— then set `site_radius` generously.

## Using your own fitness test

The GA does not know about docking: it only consumes a number per molecule.
Any test that plugs into the one-method interface works in its place:

```python
from ga_molgen.fitness import FitnessTest, register

@register
class ShapeFitness(FitnessTest):
    name = "shape"          # select with: python -m ga_molgen.cli ga --fitness shape
    columns = ["volume"]     # extra columns written to the results CSV

    def score(self, smiles):
        ...
        return {"fitness": -7.2, "volume": 312.5}
```

`fitness` is **minimised** (lower = better, as for docking scores) — if your
test scores in a direction where higher is better, return the negative. Return
`None` for a molecule that cannot be used; the GA treats it as unfit. Extra
returned keys are written alongside. Register your test in a small script,
then run the search from Python:

```python
from ga_molgen import fragments, ga
import myfitness

lib, _, _ = fragments.fragment_seeds_to_csv(["seeds.csv"], "fragments.csv")
evaluator = ga.Evaluator(lib, myfitness.ShapeFitness(), "ga_results.csv")
best, best_fitness, _ = ga.run_search(lib, evaluator, islands=4, pop_size=20,
                                      gens=5)
ga.write_results(evaluator.cache.values(), "ga_results.csv", evaluator.extra_columns)
evaluator.close()
```

Two tests ship built in: `vina_docking` (the default) and `random`, a
deterministic stand-in that needs no external tools — handy for a pipeline
smoke test (`python -m ga_molgen.cli ga --fitness random ...`) on any machine, and as the
template for a real custom test.

## CLI reference

```
python -m ga_molgen.cli fragment --seeds SEEDS.CSV [--seeds MORE.CSV ...]
                   [--out fragments.csv] [--max-sub-heavy 10]
                   [--min-count 2] [--max-scaffolds 200] [--max-subs 200]

python -m ga_molgen.cli ga --fragments fragments.csv --config target.json
             [--workdir DIR] [--fitness vina_docking|random|...]
             [--fitness-extra JSON] [--islands 4] [--pop 20] [--gens 5]
             [--max-substituents 3] [--target-molecules N]
             [--min-heavy-atoms 8] [--max-heavy-atoms 45] [--max-mw 600]
             [--mutation-rate 0.7] [--tournament-k 2] [--elitism 1]
             [--seed 2026] [--max-scaffolds 200] [--max-subs-vocab 200]
             [--exhaustiveness 8] [--num-modes 9] [--cpu 6]
             [--dock-seed 42] [--vina-bin PATH] [--quiet]
```

## Outputs

| file | contents |
|---|---|
| `fragments.csv` | the vocabulary: one row per scaffold/substituent, with frequency |
| `out/ga_results.csv` | every unique molecule the search visited, best first: SMILES, island, generation, scaffold, substituent count, fitness, plus the fitness test's own columns (docking: top-pose and in-site scores, pose statistics, pose SDF paths) |
| `out/poses/*.sdf` | full docked pose ensembles, one file per molecule |
| `out/summary.json` | the run's best molecule and settings |

## Limitations

- The shipped fitness is Vina's fast, approximate scoring function: it ranks
  candidates, it does not predict affinity. Anything near the top deserves a
  closer look (more exhaustive docking, MD, etc.), not a synthesis order.
- The GA explores combinations of seed scaffolds and substituents — its
  chemical space is bounded by the seed set. Broader scaffolds need broader
  seeds.
- The in-site filter and box settings assume a known binding site; a target
  without one needs a blind-pose workflow first.

## License

MIT — see [LICENSE](LICENSE).
