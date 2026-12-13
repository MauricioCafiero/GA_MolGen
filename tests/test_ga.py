"""GA engine tests, using the built-in RandomFitness so no external tools
are involved."""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ga_molgen import fragments as frag
from ga_molgen import ga, fitness
from ga_molgen.fitness import RandomFitness

SEEDS = [
    "c1ccccc1CC(=O)N",
    "Oc1ccc(O)cc1",
    "Cc1ccc2ccccc2c1",
    "Nc1ccc(cc1)S(N)(=O)=O",
    "CC(=O)Nc1ccc(O)cc1",
]


def _make_lib(tmp_path):
    seeds = os.path.join(str(tmp_path), "seeds.csv")
    with open(seeds, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["smiles"])
        w.writeheader()
        for smi in SEEDS:
            w.writerow({"smiles": smi})
    out = os.path.join(str(tmp_path), "fragments.csv")
    lib, _, _ = frag.fragment_seeds_to_csv([seeds], out, min_count=1,
                                           max_scaffolds=20, max_subs=20)
    return lib


def test_run_search_scores_and_logs(tmp_path):
    lib = _make_lib(tmp_path)
    results = os.path.join(str(tmp_path), "ga_results.csv")
    evaluator = ga.Evaluator(lib, RandomFitness(seed=1), results)
    try:
        best, best_fit, hit = ga.run_search(lib, evaluator, islands=2,
                                            pop_size=6, gens=2, seed=7)
    finally:
        ga.write_results(evaluator.cache.values(), results,
                         evaluator.extra_columns)
        evaluator.close()
    rows = list(csv.DictReader(open(results)))
    assert rows, "results file must have rows"
    assert all(r["fitness"] for r in rows)
    # every row's smiles parses
    from rdkit import Chem
    for r in rows:
        assert Chem.MolFromSmiles(r["smiles"]), r["smiles"]
    # cache hit: a repeated molecule is only logged once
    n_unique = len({r["smiles"] for r in rows})
    assert len(rows) == n_unique


def test_chemistry_no_dummy_leaks_into_products(tmp_path):
    from rdkit import Chem
    lib = _make_lib(tmp_path)
    rng = __import__("random").Random(3)
    for _ in range(40):
        genome = ga.random_genome(lib, rng)
        for _ in range(5):
            genome = ga.mutate(lib, genome, rng)
        mol = Chem.MolFromSmiles(genome.smiles)
        assert mol is not None, genome.smiles
        assert not any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()), \
            f"dummy atom in product: {genome.smiles}"


def test_fitness_interface_contract():
    ft = RandomFitness(seed=9)
    r = ft.score("c1ccccc1O")
    assert set(r) >= {"fitness", "random_score"}
    assert -8.0 <= r["fitness"] <= 0.0
    # the registry already holds the shipped tests; a duplicate name raises
    assert "random" in fitness.FITNESS_REGISTRY
    try:
        fitness.register(RandomFitness)
    except ValueError:
        pass
    else:
        raise AssertionError("expected duplicate-registration ValueError")


def test_resume_skips_scored_molecules(tmp_path):
    from rdkit import Chem
    lib = _make_lib(tmp_path)
    results = os.path.join(str(tmp_path), "ga_results.csv")
    e1 = ga.Evaluator(lib, RandomFitness(seed=11), results)
    rng = __import__("random").Random(0)
    for _ in range(5):
        e1.result_for(ga.random_genome(lib, rng), 1, 0)
    e1.close()
    done = ga.load_done(results)
    assert done, f"expected scored rows in {results}"

    class CountingFitness(RandomFitness):
        def __init__(self, seed=11):
            super().__init__(seed)
            self.n = 0

        def score(self, smiles):
            self.n += 1
            return super().score(smiles)

    ft = CountingFitness()
    e2 = ga.Evaluator(lib, ft, results, done=done)
    # every already-scored molecule reaches the cache WITHOUT calling the test
    for smiles in done:
        smiles = Chem.MolToSmiles(Chem.MolFromSmiles(smiles))
        genome = ga.Genome(0, {}, smiles)
        result, is_new = e2.result_for(genome, 2, 0)
        assert is_new is False
        assert ft.n == 0
    # a fresh molecule calls the test exactly once, however often it recurs
    fresh = None
    while fresh is None:
        genome = ga.random_genome(lib, rng)
        if Chem.MolToSmiles(Chem.MolFromSmiles(genome.smiles)) not in e2.cache:
            fresh = genome
    e2.result_for(fresh, 2, 1)
    e2.result_for(fresh, 2, 1)
    e2.result_for(fresh, 2, 1)
    assert ft.n == 1
    e2.close()
