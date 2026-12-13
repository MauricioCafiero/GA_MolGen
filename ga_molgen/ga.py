"""The genetic algorithm.

Genome = one scaffold from the vocabulary plus at most `max_subs` of its
substituents, each bonded at a named ring position. Molecules are READ as
genomes (scaffold index + position:substituent index) but WRITTEN as plain
SMILES assembled with RDKit: the substituent is bonded at the BRICS dummy
that marked its attachment point, never at a guessed position.

    random population -> score each member -> tournament selection, crossover,
    mutation, elitism -> next generation, repeated over independent islands
    -> every molecule the search visited, with its fitness, in one results CSV.

Fitness is plugged in from ga_molgen.fitness (see that module's docstring);
any FitnessTest subclass works, because the GA knows nothing about docking:
it only ever sees a number per molecule, lower is better.

Resumable: fitness results are appended to the results CSV as they happen
and a rerun reloads that file and skips anything already scored.

    python -m ga_molgen.cli fragment --seeds examples/sult1a3/seeds.csv ...
    python -m ga_molgen.cli ga --fragments fragments.csv --config sult1a3.json ...
"""
from __future__ import annotations

import csv
import os
import random
import time

from rdkit import Chem
from rdkit.Chem import Descriptors


class Genome:
    """Scaffold + substituents, and the RDKit assembly of its molecule."""

    __slots__ = ("scaffold_idx", "subs", "smiles")

    def __init__(self, scaffold_idx, subs, smiles):
        self.scaffold_idx = scaffold_idx
        self.subs = subs                # {scaffold atom index: sub index}
        self.smiles = smiles

    @staticmethod
    def build_smiles(lib, scaffold_idx, subs):
        """Scaffold + {atom index: substituent index} -> assembled SMILES.

        The substituent is bonded at the BRICS dummy that recorded where it
        was cut, then the dummy is removed. Guessing an attachment point
        instead -- taking "the first atom with a free hydrogen" -- hangs
        catechol through its hydroxyl OXYGEN rather than a ring carbon, so the
        dummy removes the guesswork. Returns None for anything that will not
        sanitise.
        """
        mol = Chem.MolFromSmiles(lib.scaffolds[scaffold_idx])
        if mol is None:
            return None
        combo = Chem.RWMol(mol)
        for atom_idx, sub_idx in sorted(subs.items()):
            frag = Chem.MolFromSmiles(lib.subs[sub_idx])
            if frag is None:
                return None
            dummy = next((a for a in frag.GetAtoms() if a.GetAtomicNum() == 0),
                         None)
            if dummy is None or dummy.GetDegree() != 1:
                return None
            anchor = dummy.GetNeighbors()[0].GetIdx()
            rw_frag = Chem.RWMol(frag)
            rw_frag.RemoveAtom(dummy.GetIdx())
            frag = rw_frag.GetMol()
            if dummy.GetIdx() < anchor:   # removing an atom renumbers the rest
                anchor -= 1
            offset = combo.GetNumAtoms()
            combo = Chem.RWMol(Chem.CombineMols(combo, frag))
            try:
                combo.AddBond(atom_idx, offset + anchor, Chem.BondType.SINGLE)
            except Exception:
                return None
        assembled = combo.GetMol()
        try:
            Chem.SanitizeMol(assembled)
        except Exception:
            return None
        return Chem.MolToSmiles(assembled)


# The molecule specification, applied before scoring so candidate molecules a
# campaign would throw away are never generated. Defaults are small-molecule,
# drug-like; override each part on the command line (--min-heavy-atoms,
# --max-heavy-atoms, --max-mw).
MOLECULE_SPEC = {"min_heavy_atoms": 8, "max_heavy_atoms": 45, "max_mw": 600.0}

# Unscored molecules lose every tournament to any real score: fitness is
# min-compared (lower better), docking scores are negative, so 0.0 is lower
# than nothing a real binder ever achieves.
NO_FITNESS = 0.0

OPS = ("swap_scaffold", "add_sub", "remove_sub", "replace_sub")


def validate_spec(spec):
    """A molecule-specification dict with all three keys, defaults filled."""
    final = dict(MOLECULE_SPEC)
    final.update(spec or {})
    for key in ("min_heavy_atoms", "max_heavy_atoms", "max_mw"):
        if key not in final:
            raise ValueError(f"molecule specification missing {key!r}")
    return final


def _valid_mol(mol, spec):
    """A molecule that satisfies the molecule specification, or None."""
    if mol is None:
        return None
    if (spec["min_heavy_atoms"] <= mol.GetNumHeavyAtoms()
            <= spec["max_heavy_atoms"]
            and Descriptors.MolWt(mol) <= spec["max_mw"]):
        return mol
    return None


def _validate(lib, scaf_idx, subs, spec=None):
    """Genome -> valid SMILES under the molecule specification, else None."""
    spec = spec or MOLECULE_SPEC
    smi = Genome.build_smiles(lib, scaf_idx, subs)
    if smi is None:
        return None
    if _valid_mol(Chem.MolFromSmiles(smi), spec) is None:
        return None
    return smi


def random_genome(lib, rng, spec=None):
    for _ in range(200):
        scaf_idx = rng.randrange(len(lib.scaffolds))
        locs = lib.points[scaf_idx]
        if not locs:
            continue
        k = rng.randint(0, min(3, len(locs)))
        chosen = rng.sample(locs, k) if k else []
        subs = {loc: rng.randrange(len(lib.subs)) for loc in chosen}
        smi = _validate(lib, scaf_idx, subs, spec)
        if smi is not None:
            return Genome(scaf_idx, subs, smi)
    raise RuntimeError("could not build a valid random genome after 200 tries")


def mutate(lib, genome, rng, max_subs=3, spec=None):
    """Four operators: swap the scaffold; add, remove or replace a
    substituent. An operator that finds no room to work (no free positions,
    nothing to remove) hands the job to another one, and after 50 failed
    attempts the parent is returned unchanged."""
    scaf_idx, subs = genome.scaffold_idx, dict(genome.subs)
    op = rng.choice(OPS)
    for _ in range(50):
        new_scaf, new_subs = scaf_idx, dict(subs)
        if op == "swap_scaffold":
            new_scaf = rng.randrange(len(lib.scaffolds))
            valid = set(lib.points[new_scaf])
            new_subs = {loc: s for loc, s in subs.items() if loc in valid}
            if not new_subs and valid:
                new_subs = {rng.choice(list(valid)):
                            rng.randrange(len(lib.subs))}
        elif op == "add_sub":
            free = [l for l in lib.points[scaf_idx] if l not in subs]
            if free and len(subs) < max_subs:
                new_subs[rng.choice(free)] = rng.randrange(len(lib.subs))
            else:
                op = "replace_sub"
                continue
        elif op == "remove_sub":
            if subs:
                del new_subs[rng.choice(list(subs.keys()))]
            else:
                op = "add_sub"
                continue
        elif op == "replace_sub":
            if subs:
                new_subs[rng.choice(list(subs.keys()))] = \
                    rng.randrange(len(lib.subs))
            else:
                op = "add_sub"
                continue
        smi = _validate(lib, new_scaf, new_subs, spec)
        if smi is not None:
            return Genome(new_scaf, new_subs, smi)
    return genome


def crossover(lib, a, b, rng, max_subs=3, spec=None):
    """Same scaffold: per position, take either parent's substituent.
    Different scaffolds: clone one parent and fold in one substituent value
    from the other at a free position."""
    if a.scaffold_idx == b.scaffold_idx:
        scaf_idx = a.scaffold_idx
        subs = {}
        for loc in lib.points[scaf_idx]:
            src = None
            if loc in a.subs and loc in b.subs:
                src = rng.choice([a, b])
            elif loc in a.subs:
                src = a if rng.random() < 0.5 else None
            elif loc in b.subs:
                src = b if rng.random() < 0.5 else None
            if src is not None:
                subs[loc] = src.subs[loc]
        if len(subs) > max_subs:
            subs = {k: subs[k]
                    for k in rng.sample(list(subs.keys()), max_subs)}
        smi = _validate(lib, scaf_idx, subs, spec)
        if smi is not None:
            return Genome(scaf_idx, subs, smi)
    base, other = rng.sample([a, b], 2)
    scaf_idx, subs = base.scaffold_idx, dict(base.subs)
    free = [l for l in lib.points[scaf_idx] if l not in subs]
    if free and other.subs and len(subs) < max_subs:
        subs[rng.choice(free)] = rng.choice(list(other.subs.values()))
        smi = _validate(lib, scaf_idx, subs, spec)
        if smi is not None:
            return Genome(scaf_idx, subs, smi)
    return base


class Evaluator:
    """Score genomes and cache by canonical SMILES, so a molecule reached
    again -- by elitism, crossover or convergence -- is never re-scored. Each
    result is appended to the results CSV immediately and fsynced, since
    scoring is the hours-long part of a run and a killed run must not lose it."""

    HEAD = ["mol_id", "smiles", "island", "generation", "n_atoms",
            "scaffold", "n_subs", "fitness"]

    def __init__(self, lib, fitness_test, results_path, done=None):
        self.lib = lib
        self.fitness = fitness_test
        self.results_path = results_path
        self.extra_columns = list(fitness_test.columns)
        self.fields = self.HEAD + self.extra_columns
        self.cache = dict(done or {})   # canonical SMILES -> result dict
        self.n_scored = 0

        new_file = not os.path.exists(results_path)
        self._fh = open(results_path, "a", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.fields,
                                      extrasaction="ignore")
        if new_file:
            self._writer.writeheader()
            self._fh.flush()

    def result_for(self, genome, island, generation, mol_id=None):
        canon = Chem.MolToSmiles(Chem.MolFromSmiles(genome.smiles))
        if canon in self.cache:
            return self.cache[canon], False

        n_atoms = Chem.MolFromSmiles(canon).GetNumHeavyAtoms()
        try:
            result = self.fitness.score(canon)
        except Exception as exc:        # one molecule must not kill the run
            result = {"fitness": None,
                      "status": f"{type(exc).__name__}: {exc}"[:300]}
        result.update({
            "mol_id": mol_id or f"mol{len(self.cache) + 1:05d}",
            "smiles": canon,
            "island": island,
            "generation": generation,
            "n_atoms": n_atoms,
            "scaffold": self.lib.scaffolds[genome.scaffold_idx],
            "n_subs": len(genome.subs),
        })
        self.cache[canon] = result
        self._writer.writerow({k: result.get(k, "") for k in self.fields})
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self.n_scored += 1
        if self.n_scored % 25 == 0:
            print(f"  ... {len(self.cache)} unique molecules scored "
                  f"({self.n_scored} this run)", flush=True)
        return result, True

    def close(self):
        self._fh.close()
        self.fitness.close()


def load_done(results_path):
    """Canonical SMILES -> minimal result dict, for resuming a run. Returns
    {} when the file is absent; rows without a usable fitness are skipped
    (a failed score is retried, which is the right behaviour for a run that
    died while a tool was misconfigured)."""
    done = {}
    if not os.path.exists(results_path):
        return done
    with open(results_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if not row.get("smiles") or not row.get("fitness"):
                continue
            try:
                fitness = float(row["fitness"])
            except ValueError:
                continue
            row["fitness"] = fitness
            done[row["smiles"]] = row
    return done


def _fit(evaluator, genome, island, generation):
    """Score one genome into the log; return the comparable number."""
    result, _ = evaluator.result_for(genome, island, generation)
    fitness = result.get("fitness")
    return fitness if fitness is not None else NO_FITNESS


def run_island(lib, rng, island, pop_size, gens, evaluator,
               tournament_k=2, elitism=1, mutation_rate=0.7, max_subs=3,
               spec=None, log=None, target_molecules=None, exhausted=None):
    """One independent population, evolved for `gens` generations with
    fitness from `evaluator`. Several small islands rather than one big
    population: a single population converges and stops producing new
    molecules, and the point of this search is to deliver many distinct
    molecules, not one good binder.

    `exhausted` is called after every generation; the generation loop ends
    early when --target-molecules is reached (see run_search)."""
    population = [random_genome(lib, rng, spec) for _ in range(pop_size)]
    fitness = {id(g): _fit(evaluator, g, island, 0) for g in population}

    for gen in range(1, gens + 1):
        ranked = sorted(population, key=lambda g: fitness[id(g)])
        next_pop = ranked[:elitism]

        def tournament():
            contenders = rng.sample(population, min(tournament_k, len(population)))
            return min(contenders, key=lambda g: fitness[id(g)])

        while len(next_pop) < pop_size:
            child = crossover(lib, tournament(), tournament(), rng,
                              max_subs=max_subs, spec=spec)
            if rng.random() < mutation_rate:
                child = mutate(lib, child, rng, max_subs=max_subs)
            next_pop.append(child)

        population = next_pop
        fitness = {id(g): _fit(evaluator, g, island, gen) for g in population}

        if log is not None:
            best = min(fitness.values())
            print(f"island {island} gen {gen}: best fitness {best:.3f}, "
                  f"unique so far {len(evaluator.cache)}", flush=True)
        if exhausted is not None and exhausted():
            break

    best = min(population, key=lambda g: fitness[id(g)])
    return best, fitness[id(best)]


def run_search(lib, evaluator, islands=4, pop_size=20, gens=5, seed=2026,
               tournament_k=2, elitism=1, mutation_rate=0.7, max_subs=3,
               spec=None, target_molecules=None, verbose=True):
    """The whole search: `islands` independent populations, run in sequence
    and seeded from one RNG, so a whole run is reproducible from --seed.

    With `target_molecules` set, the search stops -- mid-island, after the
    generation in which the target was reached -- once that many unique
    molecules have been scored. Returns (best Genome, its fitness, whether
    the target was hit)."""
    t0 = time.time()
    rng = random.Random(seed)
    exhausted = (lambda: len(evaluator.cache) >= target_molecules) \
        if target_molecules else None
    best_genome, best_fitness = None, NO_FITNESS
    for island in range(1, islands + 1):
        island_best, island_fitness = run_island(
            lib, rng, island, pop_size, gens, evaluator,
            tournament_k=tournament_k, elitism=elitism,
            mutation_rate=mutation_rate, max_subs=max_subs, spec=spec,
            exhausted=exhausted)
        if best_genome is None or island_fitness < best_fitness:
            best_genome, best_fitness = island_best, island_fitness
        if verbose:
            print(f"island {island}/{islands}: {len(evaluator.cache)} unique "
                  f"molecules scored, best fitness {island_fitness:.3f}, "
                  f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if exhausted and exhausted():
            if verbose:
                print(f"reached {target_molecules} unique molecules; stopping")
            break

    return best_genome, best_fitness, bool(exhausted and exhausted())


def write_results(results, out_path, extra_columns):
    """Every unique molecule, best first, written from the cache so a
    resumed run produces one complete file rather than an appended mess."""
    fields = Evaluator.HEAD + list(extra_columns)
    results = sorted(
        [r for r in results if r.get("fitness") is not None],
        key=lambda r: r["fitness"])
    with open(out_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in fields})
    return len(results)
