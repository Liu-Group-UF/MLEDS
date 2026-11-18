#!/usr/bin/env python
"""Extract per-grid-point readout features from a trained charge3net (e3) model.

For each requested structure this script runs inference and captures the tensor
that feeds the final density readout layer (``probe_model.readout`` for the e3
model, ``probe_model.readout_function`` for the DeepDFT/PaiNN models). That
tensor is the per-grid-point latent the model linearly reads density off of.

Because the readout input is a mix of e3nn irreps (0e scalars + higher-l
equivariant features), only the 0e part is rotation invariant. We therefore save
both:
  * ``scalars``    : the raw 0e channels (rotation invariant), and
  * ``invariants`` : 0e channels + per-l norms of the l>0 blocks (rotation
                     invariant, but retains anisotropy information).

We also save, per grid point, the prediction, target, error, and geometry
(distance to nearest atom / nearest adsorbate atom, nearest-atom element) so the
downstream UMAP/t-SNE script can color the embedding by error and environment.

Typical use (one structure per SLURM array task):

    python py-scripts/extract_readout_features.py \
        --config-dir configs/charge3net \
        --config-name test_chgcar_finetuned \
        --override input_dir=/path/to/inputs \
        --override checkpoint_path=./models/mp_finetuned.pt \
        --index $SLURM_ARRAY_TASK_ID \
        --max-probes 8000 \
        --adsorbate-elements C H O N \
        --output-dir evaluation_results/readout_features

Run with ``--list`` to print the test-set filenames and their indices.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

# make "import src...." work regardless of CWD
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from hydra.utils import instantiate

import ase.data

from src.charge3net.data.collate import collate_list_of_dicts
from src.charge3net.data.graph_construction import KdTreeGraphConstructor


def build_cfg(config_dir, config_name, overrides):
    config_dir = str(Path(config_dir).resolve())
    # These configs interpolate ${hydra:run.dir} into cube_dir/log_dir, which only
    # resolves inside a full Hydra run. We never use them here, so neutralize them
    # and let instantiate() resolve the rest (data/model) lazily.
    overrides = list(overrides) + ["cube_dir=null", "log_dir=."]
    with initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg


def load_model(cfg, device):
    model = instantiate(cfg.model.model)
    ckpt_path = cfg.checkpoint_path
    assert ckpt_path and Path(ckpt_path).exists(), f"checkpoint not found: {ckpt_path}"
    print(f"Loading checkpoint {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    if isinstance(ckpt, dict) and "pytorch-lightning_version" in ckpt:
        state_dict = {k.replace("network.", ""): v for k, v in ckpt["state_dict"].items()}
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = {k.replace("module.", ""): v for k, v in ckpt["model"].items()}
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = {k.replace("module.", ""): v for k, v in ckpt["state_dict"].items()}
    else:  # assume the file *is* a raw state dict
        state_dict = {k.replace("module.", ""): v for k, v in ckpt.items()}

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"WARNING: missing keys when loading checkpoint: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"WARNING: unexpected keys when loading checkpoint: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
    model.eval().to(device)
    return model


def get_readout_module(model):
    """Return (readout_module, irreps_in_or_None).

    e3 model -> Linear with .irreps_in; PaiNN/DeepDFT -> nn.Sequential, no irreps.
    """
    pm = model.probe_model
    if hasattr(pm, "readout"):
        readout = pm.readout
        irreps = getattr(readout, "irreps_in", None)
        return readout, irreps
    if hasattr(pm, "readout_function"):
        return pm.readout_function, None
    raise AttributeError("Could not find a readout layer on model.probe_model")


def split_irreps_to_invariants(feat, irreps):
    """feat: [N, irreps.dim]. Returns (scalars_0e[N, n0e], invariants[N, K], names).

    For l==0 blocks: keep raw channel values (rotation invariant).
    For l>0 blocks : take the per-channel norm over the (2l+1) components.
    """
    feat = np.asarray(feat)
    scalars = []
    invariants = []
    names = []
    offset = 0
    for mul_ir, sl in zip(irreps, irreps.slices()):
        mul = mul_ir.mul
        l = mul_ir.ir.l
        p = mul_ir.ir.p
        block = feat[:, sl]  # [N, mul*(2l+1)]
        dim = 2 * l + 1
        block = block.reshape(feat.shape[0], mul, dim)
        if l == 0:
            vals = block[:, :, 0]  # [N, mul] raw scalar values
            scalars.append(vals)
            invariants.append(vals)
            names.extend([f"l0p{p}_{i}" for i in range(mul)])
        else:
            norms = np.linalg.norm(block, axis=2)  # [N, mul] invariant
            invariants.append(norms)
            names.extend([f"l{l}p{p}_norm_{i}" for i in range(mul)])
        offset += mul * dim
    scalars = np.concatenate(scalars, axis=1) if scalars else np.zeros((feat.shape[0], 0))
    invariants = np.concatenate(invariants, axis=1)
    return scalars, invariants, names


def mic_pairwise_min_distance(probe_xyz, atom_xyz, cell):
    """Minimum-image nearest-atom distance for each probe.

    probe_xyz [N,3], atom_xyz [M,3], cell [3,3] (rows are lattice vectors).
    Returns (min_dist[N], argmin_atom[N]).
    """
    if atom_xyz.shape[0] == 0:
        return np.full(probe_xyz.shape[0], np.nan), np.full(probe_xyz.shape[0], -1, dtype=int)
    disp = probe_xyz[:, None, :] - atom_xyz[None, :, :]  # [N,M,3]
    cell = np.asarray(cell, dtype=np.float64)
    use_pbc = np.abs(np.linalg.det(cell)) > 1e-6
    if use_pbc:
        inv_cell = np.linalg.inv(cell)
        frac = disp @ inv_cell           # to fractional
        frac -= np.round(frac)           # wrap to [-0.5, 0.5)
        disp = frac @ cell               # back to cartesian (nearest image)
    dist = np.linalg.norm(disp, axis=2)  # [N,M]
    return dist.min(axis=1), dist.argmin(axis=1)


def grid_min_dist_to_atoms(grid_flat, atom_xyz, cell, chunk=400000):
    """Min minimum-image distance from each grid point to any atom in atom_xyz.

    Chunked over the (potentially millions of) grid points to bound memory.
    """
    n = grid_flat.shape[0]
    out = np.empty(n, dtype=np.float32)
    cell = np.asarray(cell, dtype=np.float64)
    use_pbc = np.abs(np.linalg.det(cell)) > 1e-6
    inv_cell = np.linalg.inv(cell) if use_pbc else None
    for s in range(0, n, chunk):
        g = grid_flat[s:s + chunk]
        disp = g[:, None, :] - atom_xyz[None, :, :]
        if use_pbc:
            frac = disp @ inv_cell
            frac -= np.round(frac)
            disp = frac @ cell
        out[s:s + chunk] = np.linalg.norm(disp, axis=2).min(axis=1)
    return out


def select_interface_probes(grid_flat, ads_xyz, cell, radius, n_interface, n_bulk, rng):
    """Pick grid indices: dense within `radius` of an adsorbate atom, sparse outside.

    Returns (selected_flat_indices, region[selected]) where region is 1 for
    interface points and 0 for bulk points. Falls back to a uniform sample of
    n_interface+n_bulk points when there are no adsorbate atoms.
    """
    n = grid_flat.shape[0]
    if ads_xyz.shape[0] == 0:
        k = min(n_interface + n_bulk, n)
        sel = rng.choice(n, size=k, replace=False)
        return sel, np.zeros(k, dtype=np.int8)

    d = grid_min_dist_to_atoms(grid_flat, ads_xyz, cell)
    inter = np.where(d < radius)[0]
    bulk = np.where(d >= radius)[0]

    pick_i = rng.choice(inter, size=min(n_interface, inter.size), replace=False) if inter.size else inter
    pick_b = rng.choice(bulk, size=min(n_bulk, bulk.size), replace=False) if bulk.size else bulk
    sel = np.concatenate([pick_i, pick_b]).astype(int)
    region = np.concatenate([np.ones(pick_i.size, np.int8), np.zeros(pick_b.size, np.int8)])
    return sel, region


def build_graph_from_indices(raw, sel_flat_idx, gc):
    """Build a model-ready graph dict from a chosen set of flat grid indices.

    Reuses the project's KdTreeGraphConstructor (num_probes=None) by handing it a
    degenerate [K,1,1] sub-grid, so probe edges are constructed exactly as in
    normal inference.
    """
    density = raw["density"]
    grid_pos = raw["grid_position"]
    spin = density.ndim == 4
    dflat = density.reshape(-1, density.shape[-1]) if spin else density.reshape(-1)
    gflat = grid_pos.reshape(-1, 3)

    sel_density = dflat[sel_flat_idx]
    sel_grid = gflat[sel_flat_idx].astype(np.float32)
    if spin:
        sub_density = sel_density.reshape(-1, 1, 1, density.shape[-1]).astype(np.float32)
    else:
        sub_density = sel_density.reshape(-1, 1, 1).astype(np.float32)
    sub_grid = sel_grid.reshape(-1, 1, 1, 3)
    return gc(sub_density, raw["atoms"], sub_grid)


def run_one(model, batch, device, readout, irreps, max_probes_batch):
    """Run inference on a single collated batch, capturing readout-input features.

    Handles probe sub-batching (the model splits >max_probes_batch probes) by
    accumulating the captured features and the corresponding probe coords/targets
    in order, then concatenating.
    """
    captured = []

    def hook(_module, inp, _out):
        captured.append(inp[0].detach().to("cpu", torch.float32))

    handle = readout.register_forward_hook(hook)

    def flat(t):
        # -> 1-D [n_probes]. For spin output ([..., 2]) take channel 0 (total density).
        t = t.detach().to("cpu", torch.float32)
        if t.dim() >= 3 and t.shape[-1] == 2:
            t = t[..., 0]
        return t.reshape(-1)

    feats, preds, targets, probe_xyz = [], [], [], []
    try:
        with torch.no_grad():
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            atom_repr = model.atom_model(batch)

            num_probes = int(batch["num_probes"].item())
            if num_probes > max_probes_batch:
                # reuse the project's probe-splitting util (reindexes probe_edges)
                from src.utils.predictions import split_batch as _split
                for sub in _split(dict(batch), max_probes_batch):
                    sub = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in sub.items()}
                    out = _call_probe_model(model, sub, atom_repr)
                    preds.append(flat(out))
                    targets.append(flat(sub["probe_target"]))
                    probe_xyz.append(sub["probe_xyz"].detach().to("cpu").reshape(-1, 3))
            else:
                out = _call_probe_model(model, batch, atom_repr)
                preds.append(flat(out))
                targets.append(flat(batch["probe_target"]))
                probe_xyz.append(batch["probe_xyz"].detach().to("cpu").reshape(-1, 3))
    finally:
        handle.remove()

    feat = torch.cat(captured, dim=0).numpy()
    pred = torch.cat(preds, dim=0).numpy()
    target = torch.cat(targets, dim=0).numpy()
    pxyz = torch.cat(probe_xyz, dim=0).numpy()
    return feat, pred, target, pxyz


def _call_probe_model(model, batch, atom_repr):
    # PaiNN passes (scalar, vector) tuple; e3/DeepDFT pass a single list
    from src.charge3net.models.densitymodel import PainnDensityModel
    if isinstance(model, PainnDensityModel):
        return model.probe_model(batch, *atom_repr)
    return model.probe_model(batch, atom_repr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", default="configs/charge3net")
    ap.add_argument("--config-name", default="test_chgcar_finetuned")
    ap.add_argument("--override", action="append", default=[],
                    help="hydra-style override, e.g. input_dir=/path checkpoint_path=...; repeatable")
    ap.add_argument("--split", choices=["train", "validation", "test"], default="train",
                    help="which split (from split_file) to draw the structure from")
    ap.add_argument("--index", type=int, default=None, help="index within --split of the structure to process")
    ap.add_argument("--filename", default=None, help="process the structure with this filename instead of --index")
    ap.add_argument("--list", action="store_true", help="list (index, filename) for --split and exit")
    ap.add_argument("--sampling", choices=["interface", "uniform"], default="interface",
                    help="interface: dense probes near adsorbate, sparse elsewhere; uniform: dataset's random sampling")
    ap.add_argument("--interface-radius", type=float, default=4.0,
                    help="grid points within this distance (A) of an adsorbate atom are the interface region")
    ap.add_argument("--n-interface", type=int, default=3500,
                    help="[interface sampling] number of probes drawn from the interface region")
    ap.add_argument("--n-bulk", type=int, default=1000,
                    help="[interface sampling] number of probes drawn from the rest of the cell (sparse)")
    ap.add_argument("--max-probes", type=int, default=0,
                    help="subsample this many grid points after extraction (0 = keep all)")
    ap.add_argument("--max-probes-batch", type=int, default=5000,
                    help="max probes per forward pass (memory); features are stitched back together")
    ap.add_argument("--adsorbate-elements", nargs="*", default=["C", "H", "O", "N"],
                    help="element symbols treated as adsorbate atoms for distance coloring")
    ap.add_argument("--adsorbate-indices", type=int, nargs="*", default=None,
                    help="explicit atom indices treated as adsorbate (overrides --adsorbate-elements)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output-dir", default="evaluation_results/readout_features")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    cfg = build_cfg(args.config_dir, args.config_name, args.override)
    datamodule = instantiate(cfg.data)
    test_set = {
        "train": datamodule.train_set,
        "validation": datamodule.val_set,
        "test": datamodule.test_set,
    }[args.split]

    # map index -> filename for listing / selection
    def index_to_filename(i):
        try:
            di = test_set.dataset_indices[i]
            subset = test_set.dataset
            member = subset.dataset.data.member_list[subset.indices[di]]
            return member
        except Exception:
            return f"<index {i}>"

    if args.list:
        for i in range(len(test_set)):
            print(i, index_to_filename(i))
        return

    if args.filename is not None:
        match = [i for i in range(len(test_set)) if index_to_filename(i) == args.filename]
        if not match:
            raise SystemExit(f"filename {args.filename} not found in test set")
        index = match[0]
    else:
        assert args.index is not None, "provide --index or --filename (or --list)"
        index = args.index

    device = torch.device(args.device)
    model = load_model(cfg, device)
    readout, irreps = get_readout_module(model)
    if irreps is None:
        print("NOTE: non-e3 model; treating the whole readout input as invariant scalars.")

    rng = np.random.default_rng(args.seed)

    # Raw structure (pre-graph-construction): density, atoms, grid positions.
    raw = test_set.dataset[test_set.dataset_indices[index]]
    filename = raw["metadata"]["filename"]
    atoms = raw["atoms"]
    atom_xyz = atoms.get_positions()
    atomic_numbers = atoms.get_atomic_numbers().astype(int)
    cell = np.array(atoms.get_cell())

    # adsorbate atom set
    if args.adsorbate_indices is not None:
        ads_mask = np.zeros(atom_xyz.shape[0], dtype=bool)
        ads_mask[np.asarray(args.adsorbate_indices, dtype=int)] = True
    else:
        ads_z = {ase.data.atomic_numbers[s] for s in args.adsorbate_elements}
        ads_mask = np.isin(atomic_numbers, list(ads_z))
    if not ads_mask.any():
        print(f"WARNING: no adsorbate atoms in {filename} (elements={args.adsorbate_elements}); "
              f"falling back to uniform sampling")

    if args.sampling == "interface":
        grid_flat = raw["grid_position"].reshape(-1, 3).astype(np.float32)
        sel_flat, region = select_interface_probes(
            grid_flat, atom_xyz[ads_mask], cell,
            args.interface_radius, args.n_interface, args.n_bulk, rng,
        )
        gc = KdTreeGraphConstructor(cutoff=float(cfg.cutoff), num_probes=None)
        graph_dict = build_graph_from_indices(raw, sel_flat, gc)
        n_inter, n_bulk = int(region.sum()), int((region == 0).sum())
        print(f"[{filename}] interface sampling: {n_inter} interface + {n_bulk} bulk probes "
              f"(radius {args.interface_radius} A)")
    else:
        graph_dict = test_set[index]
        region = None

    batch = collate_list_of_dicts([graph_dict])
    feat, pred, target, probe_xyz = run_one(
        model, batch, device, readout, irreps, args.max_probes_batch
    )

    # per-probe geometry (computed on the actually-evaluated probe coords, in order)
    nearest_dist, nearest_idx = mic_pairwise_min_distance(probe_xyz, atom_xyz, cell)
    nearest_z = atomic_numbers[nearest_idx]
    nearest_z[nearest_idx < 0] = -1
    if ads_mask.any():
        ads_dist, _ = mic_pairwise_min_distance(probe_xyz, atom_xyz[ads_mask], cell)
    else:
        ads_dist = np.full(probe_xyz.shape[0], np.nan)
    is_interface = (ads_dist < args.interface_radius).astype(np.int8)

    abs_err = np.abs(pred - target)

    # subsample grid points for tractability
    n = feat.shape[0]
    if args.max_probes and n > args.max_probes:
        sel = np.random.choice(n, size=args.max_probes, replace=False)
    else:
        sel = np.arange(n)

    scalars, invariants, names = (
        split_irreps_to_invariants(feat[sel], irreps)
        if irreps is not None
        else (feat[sel], feat[sel], [f"s{i}" for i in range(feat.shape[1])])
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(str(filename)).stem
    out_path = out_dir / f"{stem}__idx{index}.npz"
    np.savez_compressed(
        out_path,
        filename=str(filename),
        index=index,
        scalars=scalars.astype(np.float32),
        invariants=invariants.astype(np.float32),
        feature_names=np.array(names),
        pred=pred[sel].astype(np.float32),
        target=target[sel].astype(np.float32),
        abs_error=abs_err[sel].astype(np.float32),
        probe_xyz=probe_xyz[sel].astype(np.float32),
        nearest_atom_dist=nearest_dist[sel].astype(np.float32),
        nearest_atom_z=nearest_z[sel].astype(np.int16),
        nearest_ads_dist=ads_dist[sel].astype(np.float32),
        is_interface=is_interface[sel].astype(np.int8),
        interface_radius=float(args.interface_radius),
        sampling=args.sampling,
        structure_nmae=float(abs_err.sum() / (np.abs(target).sum() + 1e-12) * 100.0),
    )
    print(
        f"[{filename}] grid points: {n} (saved {len(sel)}), "
        f"NMAE={abs_err.sum() / (np.abs(target).sum() + 1e-12) * 100.0:.4f}%, "
        f"feat dim raw={feat.shape[1]} scalars={scalars.shape[1]} invariants={invariants.shape[1]}\n"
        f"  -> {out_path}"
    )


if __name__ == "__main__":
    main()
