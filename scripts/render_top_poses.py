"""Render README-ready PyMOL images of a GA run's top-scoring molecules.

Takes a ga_results.csv (as written by `ga-molgen ga`), a directory of pose
SDFs and the receptor PDB, ranks rows by fitness, and renders:

  <out>/top1.png            the best molecule in its site (cartoon + pocket
                            surface, ligand sticks, element-coloured)
  <out>/top2.png, top3.png  the next two
  <out>/site_overview.png   pocket surface with all top three overlaid

Run with the PyMOL interpreter, NOT the repo venv:

    ~/miniforge3/envs/pymol-render/bin/pymol -cq scripts/render_top_poses.py -- \
        --results out/ga_results.csv --poses out/poses \
        --receptor examples/sult1a3/receptor.pdb --out out/figures
"""
import csv
import os
import sys

from pymol import cmd


def pocket_scene(centre_obj, visible_objects):
    """Cartoon + 7 A pocket surface around centre_obj; only the ligands in
    visible_objects are displayed, centred in the view."""
    cmd.hide("everything")
    for obj in visible_objects:
        cmd.enable(obj)
    for obj in visible_objects:
        if obj != centre_obj:
            cmd.disable(obj)
    cmd.show("cartoon", "polymer")
    cmd.color("grey70", "polymer")
    cmd.set("cartoon_transparency", 0.85)
    cmd.select("pocket", f"polymer within 7.0 of {centre_obj}")
    cmd.show("surface", "pocket and polymer")
    cmd.color("grey80", "pocket and polymer")
    cmd.set("transparency", 0.45)
    for obj in visible_objects:
        cmd.show("sticks", obj)
    cmd.orient(centre_obj)
    cmd.zoom(centre_obj, 8)


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]

    def opt(flag, default=None):
        return args[args.index(flag) + 1] if flag in args else default

    results = opt("--results")
    poses = opt("--poses")
    receptor = opt("--receptor")
    out = opt("--out", "figures")
    n_top = int(opt("--top", "3"))
    for needed in (results, poses, receptor):
        if not needed:
            raise SystemExit(__doc__)
        if not os.path.exists(needed):
            raise SystemExit(f"not found: {needed}")

    os.makedirs(out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(results))
            if r.get("fitness") and float(r["fitness"]) < 0]
    rows.sort(key=lambda r: float(r["fitness"]))
    rows = rows[:n_top]
    if not rows:
        raise SystemExit("no molecules with a negative in-site score to render")

    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("ray_shadows", 0)
    cmd.load(receptor)

    colours = ("gold", "marine", "forest")
    objects = []
    for i, row in enumerate(rows, 1):
        pose = os.path.join(poses, os.path.basename(row["pose_sdf"]))
        if not os.path.exists(pose):
            raise SystemExit(f"pose file missing: {pose}")
        cmd.load(pose, f"top{i}")
        cmd.util.cbaw(f"top{i}")                      # element colours
        cmd.color(colours[i - 1], f"elem C and top{i}")
        objects.append(f"top{i}")

    # --- one image per ligand
    for obj in objects:
        pocket_scene(obj, objects)
        cmd.ray(1200, 900)
        cmd.png(os.path.join(out, f"{obj}.png"), dpi=300)

    # --- overview: pocket with all top ligands together
    cmd.hide("everything")
    for obj in objects:
        cmd.enable(obj)
        cmd.show("sticks", obj)
    cmd.show("cartoon", "polymer")
    cmd.set("cartoon_transparency", 0.85)
    cmd.select("pocket", "polymer within 7.0 of top1")
    cmd.show("surface", "pocket and polymer")
    cmd.color("grey70", "polymer")
    cmd.color("grey80", "pocket and polymer")
    cmd.set("transparency", 0.45)
    cmd.orient("top1")
    cmd.zoom("top1", 8)
    cmd.ray(1200, 900)
    cmd.png(os.path.join(out, "site_overview.png"), dpi=300)

    print(f"rendered {len(objects)} top poses -> {out}")


main()
