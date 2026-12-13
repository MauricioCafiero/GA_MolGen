"""Render README-ready PyMOL images of a GA run's top-scoring molecules.

Takes a ga_results.csv (as written by `python -m ga_molgen.cli ga`), a
directory of pose SDFs and the receptor PDB, ranks rows by fitness, and renders:

  <out>/best.png            the best molecule in its site (cartoon + pocket
                            surface, ligand sticks, element-coloured)
  <out>/second.png, third.png  the next two
  <out>/overlay.png         pocket surface with all top three overlaid, and
                            (--crystal-ligand given) the site's own
                            crystallographic ligand in magenta for comparison

Run with a PyMOL interpreter, NOT the repo venv:

    pymol -cq scripts/render_top_poses.py -- \
        --results out/ga_results.csv --poses out/poses \
        --receptor examples/sult1a3/receptor.pdb \
        --crystal-ligand examples/sult1a3/crystal_ligand.pdb \
        --out out/figures
"""
import csv
import os
import sys

from pymol import cmd


LAVENDER = [0.60, 0.51, 0.85]         # ribbon colour — clearly lavender on white
LAVENDER_PALE = [0.89, 0.86, 0.96]    # pocket surface colour


def pocket_scene(centre_obj, visible_objects, with_crystal=True):
    """Lavender ribbon + 7 A pocket surface around centre_obj; only the
    ligand in centre_obj is displayed, centred in the view. The
    crystallographic ligand, when loaded, is always shown for reference."""
    cmd.set_color("lavender", LAVENDER)
    cmd.set_color("lavender_pale", LAVENDER_PALE)
    cmd.hide("everything")
    for obj in visible_objects:
        cmd.enable(obj)
    for obj in visible_objects:
        if obj != centre_obj:
            cmd.disable(obj)
    cmd.show("cartoon", "polymer")
    cmd.color("lavender", "polymer")
    cmd.set("cartoon_transparency", 0.35)
    cmd.select("pocket", f"polymer within 7.0 of {centre_obj}")
    cmd.show("surface", "pocket and polymer")
    cmd.color("lavender_pale", "pocket and polymer")
    cmd.set("transparency", 0.7)
    for obj in visible_objects:
        cmd.show("sticks", obj)
    if with_crystal and "crystal" in cmd.get_names("objects"):
        cmd.enable("crystal")
        cmd.show("sticks", "crystal")
    cmd.orient(centre_obj)
    cmd.zoom(centre_obj, 8)


def main():
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]

    def opt(flag, default=None):
        return args[args.index(flag) + 1] if flag in args else default

    results = opt("--results")
    poses = opt("--poses")
    receptor = opt("--receptor")
    crystal = opt("--crystal-ligand")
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
    # solid backgrounds: transparent-background PNGs composite onto the page,
    # and a pale lavender protein on a GitHub dark page reads as grey on black
    cmd.set("ray_opaque_background", 1)
    cmd.set("ray_shadows", 0)
    # transparent surfaces are seen from both sides here: light the back
    # faces too, or the pocket interior renders black
    cmd.set("two_sided_lighting", 1)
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

    # the pocket's own crystallographic ligand, for comparison, in magenta —
    # shown in every image
    if crystal and os.path.exists(crystal):
        cmd.load(crystal, "crystal")
        cmd.util.cbac("crystal")
        cmd.color("magenta", "elem C and crystal")

    # --- one image per ligand
    rank_names = ("best", "second", "third")
    for i, obj in enumerate(objects, 1):
        pocket_scene(obj, objects)
        cmd.ray(1200, 900)
        cmd.png(os.path.join(out, f"{rank_names[i - 1]}.png"), dpi=300)

    # --- overview: pocket with all top ligands together
    cmd.hide("everything")
    for obj in objects:
        cmd.enable(obj)
        cmd.show("sticks", obj)
    cmd.show("cartoon", "polymer")
    cmd.color("lavender", "polymer")
    cmd.set("cartoon_transparency", 0.35)
    cmd.select("pocket", "polymer within 7.0 of top1")
    cmd.show("surface", "pocket and polymer")
    cmd.color("lavender_pale", "pocket and polymer")
    cmd.set("transparency", 0.7)
    cmd.orient("top1")
    cmd.zoom("top1", 8)
    cmd.ray(1200, 900)
    cmd.png(os.path.join(out, "overlay.png"), dpi=300)

    print(f"rendered {len(objects)} top poses -> {out}")


main()
