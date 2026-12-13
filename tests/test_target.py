"""--target-molecules stops the search at exactly the target."""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ga_molgen import fragments as frag, ga
from ga_molgen.fitness import RandomFitness

SEEDS = ["c1ccccc1CC(=O)N", "Oc1ccc(O)cc1", "Cc1ccc2ccccc2c1",
         "Nc1ccc(cc1)S(N)(=O)=O", "CC(=O)Nc1ccc(O)cc1"]


def test_target_molecules_stops(tmp_path):
    seeds = os.path.join(str(tmp_path), "seeds.csv")
    with open(seeds, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["smiles"]); w.writeheader()
        for smi in SEEDS:
            w.writerow({"smiles": smi})
    out = os.path.join(str(tmp_path), "fragments.csv")
    lib, _, _ = frag.fragment_seeds_to_csv([seeds], os.path.join(out),
                                           min_count=1, max_scaffolds=20,
                                           max_subs=20)
    results = os.path.join(str(tmp_path), "ga_results.csv")
    evaluator = ga.Evaluator(lib, RandomFitness(seed=5), results)
    try:
        best, best_fit, hit = ga.run_search(lib, evaluator, islands=4,
                                            pop_size=30, gens=30, seed=2026,
                                            target_molecules=25)
        assert hit is True
        assert len(evaluator.cache) >= 25
        # the overshoot is bounded: the target is checked per generation,
        # so at most one extra generation beyond the target is scored
        assert len(evaluator.cache) < 25 + 30 + 1
        n_scored_so_far = evaluator.n_scored
        best2, best_fit2, hit2 = ga.run_search(lib, evaluator, islands=4,
                                               pop_size=30, gens=30, seed=2026,
                                               target_molecules=25)
        # the cache carried over, so the second call is ALREADY past the
        # target: it stops immediately and scores nothing new
        assert hit2 is True
        assert evaluator.n_scored == n_scored_so_far
    finally:
        ga.write_results(evaluator.cache.values(), results,
                         evaluator.extra_columns)
        evaluator.close()


def test_molecule_specification_bounds(tmp_path):
    from rdkit import Chem
    seeds = os.path.join(str(tmp_path), "seeds.csv")
    with open(seeds, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["smiles"]); w.writeheader()
        for smi in SEEDS:
            w.writerow({"smiles": smi})
    lib, _, _ = frag.fragment_seeds_to_csv(
        [seeds], os.path.join(str(tmp_path), "fragments.csv"), min_count=1,
        max_scaffolds=20, max_subs=20)
    spec = ga.validate_spec({"max_heavy_atoms": 3})
    assert spec["min_heavy_atoms"] == 8   # defaults fill in
    rng = __import__("random").Random(0)
    for _ in range(20):
        genome = ga.random_genome(lib, rng)
        # a tiny spec rejects everything the vocabulary can assemble
        assert ga._validate(lib, genome.scaffold_idx, genome.subs,
                            {"min_heavy_atoms": 8, "max_heavy_atoms": 6,
                             "max_mw": 600}) is None
    # and the default spec accepts genomes the default search builds
    ok = 0
    for _ in range(20):
        genome = ga.random_genome(lib, rng)
        if ga._validate(lib, genome.scaffold_idx, genome.subs) is not None:
            ok += 1
    assert ok > 0
