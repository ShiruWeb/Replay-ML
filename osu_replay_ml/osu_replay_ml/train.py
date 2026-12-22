"""Offline behavior cloning on preprocessed osu!standard episodes."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


@dataclass
class Episode:
    features: np.ndarray
    xy: np.ndarray
    keys: np.ndarray
    mask: np.ndarray
    offset: np.ndarray
    groups: dict | None = None
    is_synthetic: bool = False


def read_episode(path):
    with np.load(path, allow_pickle=False) as data:
        features = data["features"].astype(np.float32)
        xy = data["xy"].astype(np.float32)
        raw_keys = data["keys"]
        mask = data["mask"].astype(bool) if "mask" in data else np.ones(len(features), bool)
        offset = data["edge_offset"].astype(np.float32) if "edge_offset" in data else np.full(xy.shape, np.nan, np.float32)
        groups = {name: str(data[name].item()).strip().lower() for name in ("beatmap_md5", "beatmapset_id", "map_family_id", "player_id") if name in data}
        is_synthetic = bool(data["is_synthetic"].item()) if "is_synthetic" in data else False
    n = len(features)
    if features.ndim != 2 or not n or not features.shape[1]:
        raise ValueError(f"{path}: features must be nonempty [T,F]")
    if any(v.shape != (n, 2) for v in (xy, raw_keys, offset)) or mask.shape != (n,):
        raise ValueError(f"{path}: inconsistent episode shapes")
    if not mask.any() or not np.isfinite(features[mask]).all():
        raise ValueError(f"{path}: no usable steps or nonfinite features")
    if not np.isin(raw_keys[mask], [0, 1, 2]).all():
        raise ValueError(f"{path}: invalid edge class")
    if not np.isfinite(xy[mask]).all():
        raise ValueError(f"{path}: nonfinite xy")
    edges = (raw_keys != 0) & mask[:, None] & np.isfinite(offset)
    if not ((offset[edges] >= 0) & (offset[edges] <= 1)).all():
        raise ValueError(f"{path}: known edge offsets must be in [0,1]")
    keys = np.where(mask[:, None], raw_keys, 0).astype(np.int64)
    return Episode(np.where(mask[:, None], features, 0), np.where(mask[:, None], xy, 0), keys, mask, offset, groups, is_synthetic)


class Windows(Dataset):
    def __init__(self, episodes, length, burn_in):
        self.episodes, self.length, self.burn_in = episodes, length, burn_in
        self.index = []
        for i, episode in enumerate(episodes):
            for start in range(0, len(episode.mask), length):
                if episode.mask[start:start + length].any():
                    self.index.append((i, start))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        i, start = self.index[index]
        ep = self.episodes[i]
        begin = max(0, start - self.burn_in)
        end = min(len(ep.mask), start + self.length)
        left = self.burn_in - (start - begin)
        right = self.length + self.burn_in - left - (end - begin)

        def pad(v, fill=0):
            return np.pad(v[begin:end], [(left, right)] + [(0, 0)] * (v.ndim - 1), constant_values=fill)

        valid = pad(ep.mask)
        loss_mask = valid.copy()
        loss_mask[:self.burn_in] = False
        return pad(ep.features), pad(ep.xy), pad(ep.keys), valid, loss_mask, pad(ep.offset, np.nan)


def class_weights(episodes, maximum=8.):
    counts = np.zeros(3, dtype=np.int64)
    for episode in episodes:
        counts += np.bincount(episode.keys[episode.mask].ravel(), minlength=3)
    weights = np.sqrt(max(int(counts[0]), 1) / np.maximum(counts, 1)).clip(1, maximum)
    weights[0] = 1
    return torch.tensor(weights, dtype=torch.float32)


def losses(output, xy, keys, valid, mask, offsets, weights):
    pred, logits, predicted_offsets, _ = output
    on_field = ((xy >= 0) & (xy <= 1)).all(dim=-1)
    aim_mask = mask & on_field
    aim = F.smooth_l1_loss(pred[aim_mask], xy[aim_mask], beta=.025) if aim_mask.any() else pred.sum() * 0
    pair = aim_mask[:, 1:] & valid[:, :-1] & on_field[:, :-1]
    if pair.any():
        pred_diff, true_diff = pred.diff(dim=1), xy.diff(dim=1)
        speed = F.smooth_l1_loss(pred_diff[pair], true_diff[pair], beta=.02)
    else:
        speed = aim * 0
    edge = F.cross_entropy(logits[mask].reshape(-1, 3), keys[mask].reshape(-1), weight=weights)
    timed = mask.unsqueeze(-1) & keys.ne(0) & offsets.isfinite()
    if timed.any():
        offset = F.smooth_l1_loss(predicted_offsets[timed], offsets[timed], beta=.1)
    else:
        offset = aim * 0
    return aim + .1 * speed + .25 * edge + .05 * offset


def run_epoch(model, loader, weights, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total = steps = 0
    for features, xy, keys, valid, mask, offsets in loader:
        features, xy, keys, valid, mask, offsets = [v.to(device) for v in (features, xy, keys, valid, mask, offsets)]
        if train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(train):
            loss = losses(model(features), xy, keys, valid, mask, offsets, weights)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
        n = int(mask.sum())
        total += float(loss.detach()) * n
        steps += n
    return total / steps


def synthetic_episodes():
    """Arbitrary learned-target tensors for testing plumbing, not gameplay."""
    def make(seed):
        rng = np.random.default_rng(seed)
        episodes = []
        for _ in range(4):
            features = rng.uniform(-1, 1, (64, 8)).astype(np.float32)
            xy = .5 + .4 * features[:, :2]
            keys = np.digitize(features[:, 2:4], [-.75, .75])
            edges = np.where(keys != 0, (features[:, 4:6] + 1) / 2, np.nan)
            episodes.append(Episode(features, xy, keys, np.ones(64, bool), edges))
        return episodes
    return make(201), make(202)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def split_assignment_digest(train_hashes, val_hashes):
    assignments = {'train': sorted(train_hashes), 'val': sorted(val_hashes)}
    return hashlib.sha256(json.dumps(assignments, sort_keys=True).encode()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs="+", type=Path, help="Preprocessed training NPZ paths")
    parser.add_argument("--val", nargs="+", type=Path, help="Disjoint validation NPZ paths")
    parser.add_argument("--synthetic", action="store_true", help="Pipeline smoke check with non-gameplay tensors")
    parser.add_argument("--out", type=Path, required=True, help="Best-validation checkpoint path")
    parser.add_argument("--model", choices=["gru", "mlp"], default="gru")
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--burn-in", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--edge-weight-scale", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if min(args.epochs, args.length, args.hidden_dim, args.batch_size) <= 0 or args.burn_in < 0 or not np.isfinite(args.lr) or args.lr <= 0 or not np.isfinite(args.edge_weight_scale) or args.edge_weight_scale <= 0:
        parser.error("epochs, length, hidden dim, batch size, and lr must be positive; burn-in nonnegative")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if args.synthetic == bool(args.train or args.val) or (not args.synthetic and not (args.train and args.val)):
        parser.error("choose --synthetic alone, or provide both --train and --val")
    if args.out.resolve() in {p.resolve() for p in (args.train or []) + (args.val or [])}:
        parser.error("output checkpoint would overwrite a data input")
    if args.synthetic:
        train, val = synthetic_episodes()
        label = "synthetic_non_gameplay"
        assignment_digest = None
        fingerprints = None
        split_protocol = 'synthetic_separate_seeds'
    else:
        if set(p.resolve() for p in args.train) & set(p.resolve() for p in args.val):
            parser.error("train/validation files overlap")
        train_hashes, val_hashes = [[file_digest(p) for p in paths] for paths in (args.train, args.val)]
        if set(train_hashes) & set(val_hashes):
            parser.error("train/validation files have duplicate content")
        assignment_digest = split_assignment_digest(train_hashes, val_hashes)
        train, val = [read_episode(p) for p in args.train], [read_episode(p) for p in args.val]
        kinds = {e.is_synthetic for e in train + val}
        if len(kinds) > 1:
            parser.error("synthetic episodes cannot be mixed with other inputs")
        label = "synthetic_non_gameplay" if True in kinds else "user_supplied_npz"
        complete_metadata = True
        for key in ("beatmap_md5", "beatmapset_id", "map_family_id", "player_id"):
            groups = [{(ep.groups or {}).get(key) for ep in eps} - {None, "", "-1", "0"} for eps in (train, val)]
            if groups[0] & groups[1]:
                parser.error(f"train/validation share {key}")
            if key != "map_family_id" and any((ep.groups or {}).get(key) in (None, "", "-1", "0") for ep in train + val):
                complete_metadata = False
        split_protocol = "mapset_and_player_metadata_checked" if complete_metadata else "partial_metadata_user_must_verify"
        from .metrics.evaluation import fingerprint, read_episode as eval_episode
        fingerprints = {split: [fingerprint(eval_episode(path)) for path in paths] for split, paths in (("train", args.train), ("val", args.val))}
        if set(fingerprints["train"]) & set(fingerprints["val"]):
            parser.error("train/validation share decoded replay content")
    dim = train[0].features.shape[1]
    if any(e.features.shape[1] != dim for e in train + val):
        parser.error("all episodes must have the same feature dimension")

    from .model import GRUPolicy, MLPPolicy
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = (GRUPolicy if args.model == "gru" else MLPPolicy)(dim, hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    tr_loader = DataLoader(Windows(train, args.length, args.burn_in), args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    va_loader = DataLoader(Windows(val, args.length, args.burn_in), args.batch_size)
    weights = class_weights(train).to(device)
    weights[1:] *= args.edge_weight_scale
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    off_field = {name: sum(int((ep.mask & ((ep.xy < 0) | (ep.xy > 1)).any(axis=1)).sum()) for ep in eps) for name, eps in (('train', train), ('val', val))}
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, tr_loader, weights, device, optimizer)
        val_loss = run_epoch(model, va_loader, weights, device)
        metrics = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, dataset_label=label, off_field_xy_masked=off_field, split_assignment_sha256=assignment_digest, split_protocol=split_protocol)
        print(json.dumps(metrics, allow_nan=False), flush=True)
        if val_loss < best:
            best = val_loss
            tmp = args.out.with_suffix(args.out.suffix + ".tmp")
            torch.save(dict(model_state=model.state_dict(), model_kind=args.model, input_dim=dim, hidden_dim=args.hidden_dim, seed=args.seed, episode_fingerprints=fingerprints, train_settings=dict(length=args.length, burn_in=args.burn_in, batch_size=args.batch_size, lr=args.lr, edge_weight_scale=args.edge_weight_scale, torch_version=str(torch.__version__)), **metrics), tmp)
            tmp.replace(args.out)


if __name__ == "__main__":
    main()
