"""Command-line entry point. Two subcommands:

    python -m ga_molgen.cli fragment   seed SMILES CSV -> fragments.csv
    python -m ga_molgen.cli ga         fragments.csv + receptor config -> results.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile

from . import fragments as frag
from . import ga
from .fitness import make_fitness, FITNESS_REGISTRY


def _receptor_config(path):
    """A receptor/box JSON: {receptor_pdb, center, box_edge, site_radius}.

    `receptor_pdb` is resolved relative to the JSON's directory, so moving a
    config with its receptor does not break it."""
    with open(path) as fh:
        cfg = json.load(fh)
    required = ("receptor_pdb", "center", "box_edge")
    missing = [k for k in required if k not in cfg]
    if missing:
        raise SystemExit(f"{path}: missing {', '.join(missing)}")
    rec = os.path.join(os.path.dirname(os.path.abspath(path)),
                       cfg["receptor_pdb"]) \
        if not os.path.isabs(cfg["receptor_pdb"]) else cfg["receptor_pdb"]
    if not os.path.exists(rec):
        raise SystemExit(f"{path}: receptor not found: {rec}")
    center = cfg["center"]
    if not (isinstance(center, list) and len(center) == 3):
        raise SystemExit(f"{path}: center must be [x, y, z] in A")
    return rec, [float(c) for c in center], float(cfg["box_edge"]), \
        float(cfg.get("site_radius", 6.0))


def cmd_fragment(args):
    lib, n_mols, n_rows = frag.fragment_seeds_to_csv(
        args.seeds, args.out, max_sub_heavy=args.max_sub_heavy,
        min_count=args.min_count, max_scaffolds=args.max_scaffolds,
        max_subs=args.max_subs)
    print(f"seed molecules     : {n_mols}")
    print(f"fragment rows      : {n_rows} -> {args.out}")
    print(f"scaffolds in vocab : {lib.n_usable_scaffolds} usable "
          f"(of {len(lib.scaffolds)})")
    print(f"substituents       : {len(lib.subs)}")


def cmd_ga(args):
    rec, center, edge, radius = _receptor_config(args.config)
    workdir = args.workdir or tempfile.mkdtemp(prefix="ga_molgen_")
    os.makedirs(workdir, exist_ok=True)
    results_path = os.path.join(workdir, "ga_results.csv")

    lib = frag.FragmentLibrary.load(args.fragments, args.max_scaffolds,
                                    args.max_subs_vocab)
    usable = lib.n_usable_scaffolds
    print(f"vocabulary: {len(lib.scaffolds)} scaffolds ({usable} with free "
          f"positions), {len(lib.subs)} substituents <- {args.fragments}")
    if not usable:
        raise SystemExit("no scaffold has a free ring position to attach to")

    fitness_kwargs = {}
    if args.fitness == "vina_docking":
        fitness_kwargs = dict(receptor_pdb=rec, center=center, box_edge=edge,
                              site_radius=radius,
                              exhaustiveness=args.exhaustiveness,
                              num_modes=args.num_modes, cpu=args.cpu,
                              seed=args.dock_seed, vina_bin=args.vina_bin,
                              poses_dir=os.path.join(workdir, "poses"))
    else:
        if args.fitness_extra:
            fitness_kwargs = dict(json.loads(args.fitness_extra))
    fitness_test = make_fitness(args.fitness, **fitness_kwargs)

    done = ga.load_done(results_path)
    if done:
        print(f"resuming: {len(done)} molecules already scored")
    evaluator = ga.Evaluator(lib, fitness_test, results_path, done=done)

    spec = ga.validate_spec({
        k: v for k, v in (("min_heavy_atoms", args.min_heavy_atoms),
                          ("max_heavy_atoms", args.max_heavy_atoms),
                          ("max_mw", args.max_mw)) if v is not None})
    try:
        best_genome, best_fitness, hit_target = ga.run_search(
            lib, evaluator, islands=args.islands, pop_size=args.pop,
            gens=args.gens, seed=args.seed,
            tournament_k=args.tournament_k, elitism=args.elitism,
            mutation_rate=args.mutation_rate, max_subs=args.max_substituents,
            spec=spec, target_molecules=args.target_molecules,
            verbose=not args.quiet)
    finally:
        # rewrite the full results file, best first, from the cache
        n = ga.write_results(evaluator.cache.values(), results_path,
                             evaluator.extra_columns)
        evaluator.close()

    print(f"\n{len(evaluator.cache)} unique molecules scored "
          f"({evaluator.n_scored} this run)"
          + (f" -- target of {args.target_molecules} reached"
             if hit_target else ""))
    print(f"best fitness: {best_fitness:.3f}")
    if args.fitness == "vina_docking" and best_fitness < 0:
        print(f"best molecule : {best_genome.smiles}")
    print(f"results       : {results_path}")

    summary = os.path.join(workdir, "summary.json")
    with open(summary, "w") as fh:
        json.dump({"fitness": best_fitness,
                   "smiles": best_genome.smiles,
                   "n_unique": len(evaluator.cache),
                   "target_molecules": args.target_molecules,
                   "target_reached": hit_target,
                   "fitness_test": args.fitness,
                   "config": args.config}, fh, indent=2)
        fh.write("\n")
    print(f"summary       : {summary}")
    print(f"workdir       : {workdir}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m ga_molgen.cli",
        description="A genetic algorithm for molecular generation: fragment "
                    "a seed set, evolve scaffold+substituent molecules, score "
                    "them with a pluggable fitness test (AutoDock Vina by "
                    "default).")
    sub = ap.add_subparsers(dest="command", required=True)

    p_fr = sub.add_parser("fragment",
                          help="fragment seed molecules into a vocabulary",
                          description=frag.__doc__)
    p_fr.add_argument("--seeds", action="append", required=True,
                      help="input CSV with a smiles column; repeat to pool "
                           "sets")
    p_fr.add_argument("--out", default="fragments.csv")
    p_fr.add_argument("--max-sub-heavy", type=int, default=10,
                      help="largest substituent kept, in heavy atoms "
                           "(default 10)")
    p_fr.add_argument("--min-count", type=int, default=2,
                      help="drop substituents seen fewer than this many "
                           "times (default 2)")
    p_fr.add_argument("--max-scaffolds", type=int, default=frag.MAX_SCAFFOLDS)
    p_fr.add_argument("--max-subs", type=int, default=frag.MAX_SUBS_VOCAB)
    p_fr.set_defaults(func=cmd_fragment)

    p_ga = sub.add_parser("ga", help="run the genetic algorithm")
    p_ga.add_argument("--fragments", required=True,
                      help="fragments.csv from `python -m ga_molgen.cli fragment`")
    p_ga.add_argument("--config", required=True,
                      help="receptor/box JSON: {receptor_pdb, center, "
                           "box_edge, site_radius}")
    p_ga.add_argument("--workdir", default=None,
                      help="where results.csv, poses and the receptor PDBQT "
                           "are written (default: a fresh temp dir)")
    p_ga.add_argument("--fitness", default="vina_docking",
                      choices=sorted(FITNESS_REGISTRY),
                      help="fitness test (default: vina_docking)")
    p_ga.add_argument("--fitness-extra", default=None,
                      help='JSON of extra kwargs for a non-default fitness '
                           'test, e.g. \'{"seed": 7}\'')
    p_ga.add_argument("--islands", type=int, default=4,
                      help="independent populations (default 4)")
    p_ga.add_argument("--pop", type=int, default=20,
                      help="population size (default 20)")
    p_ga.add_argument("--gens", type=int, default=5,
                      help="generations per island (default 5)")
    p_ga.add_argument("--max-substituents", type=int, default=3,
                      help="max substituents per molecule (default 3)")
    p_ga.add_argument("--mutation-rate", type=float, default=0.7)
    p_ga.add_argument("--tournament-k", type=int, default=2)
    p_ga.add_argument("--elitism", type=int, default=1)
    p_ga.add_argument("--seed", type=int, default=2026,
                      help="RNG seed; a whole run is reproducible from it")
    p_ga.add_argument("--min-heavy-atoms", type=int, default=None,
                      help="molecule specification: smallest heavy-atom count "
                           "generated (default 8)")
    p_ga.add_argument("--max-heavy-atoms", type=int, default=None,
                      help="molecule specification: largest heavy-atom count "
                           "generated (default 45)")
    p_ga.add_argument("--max-mw", type=float, default=None,
                      help="molecule specification: largest molecular weight "
                           "generated (default 600 Da)")
    p_ga.add_argument("--target-molecules", type=int, default=None,
                      help="stop as soon as this many unique molecules have "
                           "been scored (default: none -- the full island x "
                           "pop x gens plan runs out)")
    p_ga.add_argument("--max-scaffolds", type=int, default=frag.MAX_SCAFFOLDS)
    p_ga.add_argument("--max-subs-vocab", type=int, default=frag.MAX_SUBS_VOCAB)
    # docking settings (vina_docking fitness only)
    p_ga.add_argument("--exhaustiveness", type=int, default=8)
    p_ga.add_argument("--num-modes", type=int, default=9)
    p_ga.add_argument("--cpu", type=int, default=6)
    p_ga.add_argument("--dock-seed", type=int, default=42,
                      help="Vina seed (default 42)")
    p_ga.add_argument("--vina-bin", default=None,
                      help="path to the Vina >= 1.2 binary; else the VINA_BIN "
                           "environment variable, else PATH")
    p_ga.add_argument("--quiet", action="store_true")
    p_ga.set_defaults(func=cmd_ga)

    args = ap.parse_args(argv)
    if args.command == "ga" and args.fitness == "vina_docking" \
            and args.fitness_extra:
        raise SystemExit("--fitness-extra is for non-default fitness tests")
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
