"""Self-contained AutoDock Vina docking core.

Receptor PDB -> rigid PDBQT (Open Babel), ligand SMILES -> 3D conformer
(RDKit ETKDG + MMFF) -> PDBQT (Open Babel), Vina CLI run, pose-ensemble
parsing. Every fitness evaluation of every molecule goes through exactly
this path, so scores from different molecules of the same run, and of
different runs with the same settings, are comparable.

In-site pose filter
-------------------
Vina's top-ranked pose is not always in the pocket. A pose counts as
in-site when its heavy-atom centroid lies within `site_radius` of the box
centre. The raw top-pose score and the in-site score are both recorded, so
the filter's effect is auditable rather than hidden.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


class DockError(Exception):
    """Recoverable docking failure (bad SMILES, Vina crash, obabel error)."""


def _put_venv_bin_on_path():
    """Make this interpreter's own bin/ reachable without venv activation.

    openbabel-wheel installs the `obabel` CLI into <sys.prefix>/bin, which is
    on PATH only while the venv is activated. A fallback at call time silently
    misses the first subprocess call; do it once, at import.
    """
    venv_bin = os.path.join(sys.prefix, "bin")
    if not venv_bin or not os.path.isdir(venv_bin):
        return
    path = os.environ.get("PATH", "")
    if venv_bin not in path.split(os.pathsep):
        os.environ["PATH"] = venv_bin + os.pathsep + path


_put_venv_bin_on_path()


# PDBQT autodock types that are hydrogens (H = nonpolar, HD = polar donor H)
HYDROGEN_TYPES = {"H", "HD"}


# --- tool discovery ---------------------------------------------------------

def find_vina_bin(explicit=None):
    """Locate the Vina >= 1.2 CLI binary: explicit path, else env VINA_BIN,
    else `vina` on PATH."""
    if explicit:
        if not os.path.exists(explicit):
            raise DockError(f"vina binary not found: {explicit}")
        return explicit
    env = os.environ.get("VINA_BIN")
    if env:
        if not os.path.exists(env):
            raise DockError(f"VINA_BIN set but not found: {env}")
        return env
    found = shutil.which("vina")
    if found:
        return os.path.abspath(found)
    raise DockError(
        "Vina binary not found. Install AutoDock Vina >= 1.2 "
        "(e.g. `mamba install -c conda-forge vina`) and either put it on PATH "
        "or point the VINA_BIN environment variable at the binary.")


def require(tool):
    """Fail early and clearly if `tool` is not callable as a bare name."""
    if shutil.which(tool) is None:
        raise DockError(f"required tool '{tool}' not found on PATH "
                        f"(nor in {os.path.join(sys.prefix, 'bin')}).")


# --- prep steps -------------------------------------------------------------

def _run(cmd, label):
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise DockError(f"{label} failed (exit {res.returncode})\n"
                        f"  cmd: {' '.join(cmd)}\n  stderr: {res.stderr.strip()}")
    return res.stdout


def build_ligand_3d(smiles, sdf_path):
    """SMILES -> 3D conformer (RDKit ETKDG + MMFF) -> SDF."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise DockError(f"could not parse SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, randomSeed=0xF1A9) != 0:
        raise DockError(f"RDKit 3D embedding failed for SMILES: {smiles}")
    try:
        AllChem.MMFFOptimizeMolecule(mol)
    except Exception:
        AllChem.UFFOptimizeMolecule(mol)
    w = Chem.SDWriter(sdf_path)
    w.write(mol)
    w.close()


def build_ligand_pdbqt(smiles, sdf_path, pdbqt_path):
    """SMILES -> 3D conformer -> SDF -> PDBQT (Open Babel)."""
    build_ligand_3d(smiles, sdf_path)
    _run(["obabel", "-isdf", sdf_path, "-opdbqt", "-O", pdbqt_path],
         f"ligand SDF->PDBQT ({smiles})")
    with open(pdbqt_path) as fh:
        lines = fh.readlines()
    if not any(line.startswith(("ROOT", "BRANCH")) for line in lines):
        print("ga_molgen: warning - ligand PDBQT has no torsion-tree records; "
              "Vina may treat it as rigid.", file=sys.stderr)
    return len(lines)


def build_receptor_pdbqt(pdb_path, pdbqt_path):
    """Receptor PDB -> rigid PDBQT (Open Babel). -h adds hydrogens (Vina only
    uses polar H, but extra H is harmless); -xr writes a RIGID molecule, since
    torsion-tree records are only valid in the --flex side-chain file and Vina
    rejects them in the receptor."""
    _run(["obabel", "-ipdb", pdb_path, "-h", "-opdbqt", "-xr", "-O", pdbqt_path],
         "receptor PDB->PDBQT")
    with open(pdbqt_path) as fh:
        n = sum(1 for line in fh if line.startswith("ATOM"))
    return n


# --- run + parse ------------------------------------------------------------

def run_vina(vina_bin, rec_pdbqt, lig_pdbqt, center, size, args, out_pdbqt):
    """Run Vina and return its stdout (the mode table).

    Vina >= 1.2 dropped the --log flag; the table arrives on stdout.
    """
    cmd = [
        vina_bin,
        "--receptor", rec_pdbqt,
        "--ligand", lig_pdbqt,
        "--center_x", str(center[0]), "--center_y", str(center[1]),
        "--center_z", str(center[2]),
        "--size_x", str(size[0]), "--size_y", str(size[1]),
        "--size_z", str(size[2]),
        "--out", out_pdbqt,
        "--exhaustiveness", str(args.exhaustiveness),
        "--num_modes", str(args.num_modes),
    ]
    if args.cpu:
        cmd += ["--cpu", str(args.cpu)]
    if args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise DockError(f"Vina failed (exit {res.returncode})\n"
                        f"  stderr: {res.stderr.strip()}\n"
                        f"  stdout: {res.stdout.strip()}")
    return res.stdout


def parse_pdbqt_poses(path):
    """[(score, [(x, y, z), ...heavy-only atoms]), ...] per MODEL, in Vina order."""
    poses, score, coords = [], None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith("MODEL"):
                score, coords = None, []
            elif line.startswith("REMARK VINA RESULT"):
                try:
                    score = float(line.split()[3])
                except (IndexError, ValueError):
                    score = None
            elif line.startswith(("ATOM", "HETATM")):
                atype = line[77:79].strip() or line[76:78].strip()
                if atype in HYDROGEN_TYPES:
                    continue
                try:
                    coords.append((float(line[30:38]), float(line[38:46]),
                                   float(line[46:54])))
                except ValueError:
                    continue
            elif line.startswith("ENDMDL"):
                if score is not None and coords:
                    poses.append((score, coords))
                score, coords = None, []
    if score is not None and coords:        # single-MODEL file with no ENDMDL
        poses.append((score, coords))
    return poses


# --- the whole per-molecule protocol ---------------------------------------

FIELDS = ["smiles", "heavy_atoms", "vina_score_top", "vina_score_insite",
          "insite_centroid_dist", "ligand_efficiency", "n_poses",
          "n_poses_in_site", "status", "detail", "pose_sdf", "seconds"]


def dock_one(smiles, site, vina_bin, vina_args, poses_dir, workdir=None):
    """Dock ONE molecule: embed -> PDBQT -> Vina -> parse poses -> in-site
    filter. Never raises on a single bad molecule; it returns its row with
    `status` set instead. Returns a dict over FIELDS.

    `site` carries rec_pdbqt, center, size, radius; the receptor PDBQT should
    be built once beforehand with build_receptor_pdbqt().
    """
    import time
    t0 = time.time()
    workdir = workdir or tempfile.mkdtemp(prefix="ga_dock_")
    os.makedirs(poses_dir, exist_ok=True)
    # one pose file per molecule, named by InChIKey
    mol = Chem.MolFromSmiles(smiles)
    tag = Chem.MolToInchiKey(mol)[:40] if mol else smiles.replace("/", "-")[:40]
    pose_sdf = os.path.join(poses_dir, f"{tag}.sdf")
    tmp_sdf = os.path.join(workdir, "lig.sdf")
    tmp_pdbqt = os.path.join(workdir, "lig.pdbqt")
    out_pdbqt = os.path.join(workdir, "out.pdbqt")

    row = dict.fromkeys(FIELDS, "")
    row["smiles"] = smiles
    try:
        build_ligand_pdbqt(smiles, tmp_sdf, tmp_pdbqt)
        run_vina(vina_bin, site.rec_pdbqt, tmp_pdbqt, site.center, site.size,
                 vina_args, out_pdbqt)
        poses = parse_pdbqt_poses(out_pdbqt)
        if not poses:
            row.update(status="failed")
        else:
            nheavy = len(poses[0][1])
            dists = []
            for score, coords in poses:
                ctr = [sum(c[k] for c in coords) / len(coords) for k in range(3)]
                dists.append(math.dist(ctr, site.center))
            in_site = [k for k, d in enumerate(dists) if d <= site.radius]
            row.update(heavy_atoms=nheavy,
                       n_poses=len(poses),
                       n_poses_in_site=len(in_site),
                       vina_score_top=f"{poses[0][0]:.2f}",
                       all_pose_scores=";".join(f"{p[0]:.2f}" for p in poses))
            # Save the whole pose ensemble: Vina computed all of these and
            # only a re-dock brings them back. The scored pose is model
            # `insite_mode` within the file.
            _run(["obabel", "-ipdbqt", out_pdbqt, "-osdf", "-O", pose_sdf],
                 "pose ensemble -> SDF")
            row["pose_sdf"] = pose_sdf
            if in_site:
                # poses are in ascending (best-first) score order, so the
                # first in-site pose is the best one
                k = in_site[0]
                row.update(vina_score_insite=f"{poses[k][0]:.2f}",
                           insite_centroid_dist=f"{dists[k]:.2f}",
                           ligand_efficiency=f"{-poses[k][0] / nheavy:.4f}",
                           status="ok")
            else:
                row.update(status="no_insite_pose")
    except DockError as exc:
        row.update(status="failed",
                   detail=str(exc).replace("\n", " ")[:300])
    except Exception as exc:          # one molecule must not kill the run
        row.update(status="error",
                   detail=f"{type(exc).__name__}: {exc}".replace("\n", " ")[:300])

    row["seconds"] = f"{time.time() - t0:.1f}"
    for path in (tmp_sdf, tmp_pdbqt, out_pdbqt):
        if os.path.exists(path):
            os.remove(path)
    return row
