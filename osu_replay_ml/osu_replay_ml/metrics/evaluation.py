"""Offline imitation evaluation; deliberately never reports osu! gameplay score."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Mapping

import numpy as np


def _arrays(episode):
    x = np.asarray(episode["features"])
    y = np.asarray(episode["xy"])
    k = np.asarray(episode["keys"])
    if x.ndim != 2 or not x.size or y.shape != (len(x), 2) or k.shape != y.shape:
        raise ValueError("Invalid features/xy/keys shape")
    if k.dtype.kind not in "iu" or not np.isin(k, [0, 1, 2]).all():
        raise ValueError("Keys must be integer edge classes 0/1/2")
    m = np.asarray(episode.get("mask", np.ones(len(x), bool)))
    if m.shape != (len(x),) or not np.isin(m, [0, 1]).all() or not np.any(m):
        raise ValueError("Invalid or empty evaluation mask")
    m = m.astype(bool)
    if not np.isfinite(x).all() or not np.isfinite(y[m]).all():
        raise ValueError("Nonfinite features or valid targets")
    return x, y, k, m


def audit_holdout(rows, *, mode="human"):
    """Audit the caller's full partition manifest, including train and validation.

    Return test rows, or raise. Each row has split, source_type, mapset_id,
    player_id, replay_id and optional map_group_id (near-duplicate/audio group).
    This is not a provenance verifier: only vetted source metadata is admissible.
    """
    if mode not in {"human", "synthetic"}:
        raise ValueError("Unsupported data provenance")
    seen = defaultdict(set)
    test = []
    train = 0
    for row in rows:
        part = row.get("split")
        if part == "validation":
            part = "val"
        if part not in {"train", "val", "test"}:
            raise ValueError("Use train, val or test split")
        if row.get("source_type") != mode:
            raise ValueError("Mixed or unverified provenance")
        for key in ("mapset_id", "player_id", "replay_id", "map_group_id",
                    "map_hash", "episode_hash"):
            value = row.get(key, row.get({"mapset_id": "beatmapset_id",
                                          "map_group_id": "map_family_id",
                                          "map_hash": "beatmap_md5"}.get(key)))
            if value is None and key in {"map_group_id", "map_hash", "episode_hash"}:
                continue
            if value is None or isinstance(value, bool) or not str(value).strip():
                raise ValueError(f"Missing leakage metadata: {key}")
            seen[key, str(value)].add(part)
        if part == "test":
            test.append(row)
        elif part == "train":
            train += 1
    if not test or not train:
        raise ValueError("Need non-empty train and test splits")
    conflicts = sorted({key for (key, _), parts in seen.items() if len(parts) > 1})
    if conflicts:
        raise ValueError("Cross-split leakage: " + ", ".join(conflicts))
    replay_ids = [str(row["replay_id"]) for row in test]
    hashes = [str(row["episode_hash"]) for row in test if row.get("episode_hash")]
    if len(set(replay_ids)) != len(replay_ids) or len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate test replays")
    return test


def fingerprint(episode):
    """Hash decoded episode content rather than zip metadata or filenames."""
    _, y, k, m = _arrays(episode)
    h = sha256()
    for a in (np.asarray(y[m], dtype="<f8"), np.asarray(k[m], dtype=np.uint8),
              np.asarray(m, dtype=np.uint8)):
        h.update(np.asarray(a.shape, dtype="<i8").tobytes())
        h.update(a.tobytes(order="C"))
    return h.hexdigest()


def read_episode(path: str | Path):
    with np.load(path, allow_pickle=False) as data:
        result = {key: data[key] for key in ("features", "xy", "keys", "mask", "edge_offset")
                  if key in data.files}
        for name in ("is_synthetic", "player_id", "beatmapset_id", "beatmap_md5", "map_family_id"):
            if name in data.files:
                result[name] = data[name].item()
    _arrays(result)
    return result


def _counts(actual, predicted, event):
    actual, predicted = actual == event, predicted == event
    return (int((actual & predicted).sum()), int((~actual & predicted).sum()),
            int((actual & ~predicted).sum()))


def _prf(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": (2 * tp) / (2 * tp + fp + fn) if tp + fp + fn else None}


def score_episode(episode, prediction, *, initial_keys=None):
    """Score only imitation. Exact-frame edge F1; offsets in original dataset units."""
    _, y, k, m = _arrays(episode)
    xy, pred = np.asarray(prediction["xy"]), np.asarray(prediction["keys"])
    if xy.shape != y.shape or pred.shape != k.shape:
        raise ValueError("Invalid prediction shape")
    if not np.isfinite(xy).all() or not np.isin(pred, [0, 1, 2]).all():
        raise ValueError("Nonfinite predictions or invalid keys")
    error = np.linalg.norm(xy[m] - y[m], axis=-1)
    press = (k[m] == 1).any(axis=-1)
    report = {
        "valid_frames": int(m.sum()),
        "cursor_distance_mean": float(error.mean()),
        "cursor_distance_p95": float(np.percentile(error, 95)),
        "cursor_distance_at_human_press_mean": float(error[press].mean()) if press.any() else None,
        "press_exact_frame": _prf(*_counts(k[m], pred[m], 1)),
        "release_exact_frame": _prf(*_counts(k[m], pred[m], 2)),
        "invalid_transitions": None,
        "matched_edge_offset_mae": None,
        "matched_edges": 0,
    }
    if initial_keys is not None:
        state = np.array(initial_keys, copy=True)
        if state.shape != (2,) or not np.isin(state, [0, 1]).all():
            raise ValueError("initial_keys must be two boolean states")
        illegal = 0
        for edge, valid in zip(pred, m):
            illegal += int(valid) * int((((edge == 1) & (state == 1)) |
                                          ((edge == 2) & (state == 0))).sum())
            state[edge == 1] = 1
            state[edge == 2] = 0
        report["invalid_transitions"] = illegal
    if "edge_offset" in prediction and "edge_offset" in episode:
        target = np.asarray(episode["edge_offset"])
        offset = np.asarray(prediction["edge_offset"])
        if target.shape != k.shape or offset.shape != k.shape:
            raise ValueError("Invalid edge_offset shape")
        matched = m[:, None] & (k != 0) & (k == pred) & np.isfinite(target)
        if not np.isfinite(offset[matched]).all():
            raise ValueError("Invalid matched offset")
        if matched.any():
            report["matched_edge_offset_mae"] = float(np.abs(offset[matched] - target[matched]).mean())
            report["matched_edges"] = int(matched.sum())
    return report


def rollout(model, episode, *, feature_fn=None, map_only=False, legal_edges=False):
    """Propagate hidden state and prediction feedback; never use targets as model input.

    map_only=True is valid only for features known to be exogenous beatmap/time
    features. Otherwise a step function must regenerate action-dependent
    features from (step, previous_prediction), without capturing target data.
    """
    if not map_only and feature_fn is None:
        raise ValueError("Full rollout needs map-only inputs or predicted-feedback feature_fn")
    import torch

    x = np.asarray(episode["features"])
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("Invalid rollout features")
    param = next(model.parameters(), None)
    device = param.device if param is not None else "cpu"
    outputs = {"xy": [], "keys": [], "edge_offset": []}
    prior_training = model.training
    model.eval()
    hidden, previous = None, None
    held = torch.zeros(2, dtype=torch.bool, device=device)
    try:
        with torch.inference_mode():
            for i, feat in enumerate(x):
                if feature_fn is not None:
                    feat = np.asarray(feature_fn(i, previous))
                    if feat.shape != x[i].shape or not np.isfinite(feat).all():
                        raise ValueError("Invalid regenerated features")
                input_ = torch.as_tensor(feat, dtype=torch.float32, device=device)[None, None]
                p = model(input_, hidden)
                hidden = p.hidden
                logits = p.key_logits[0, 0]
                if not bool(torch.isfinite(logits).all()):
                    raise ValueError("Nonfinite key logits")
                if legal_edges:
                    # Match the benchmark's state-dependent legal action mask.
                    legal = torch.stack((torch.ones_like(held), ~held, held), dim=-1)
                    logits = logits.masked_fill(~legal, -torch.inf)
                edges = logits.argmax(dim=-1)
                held = torch.where(edges == 0, held, edges == 1)
                previous = {"xy": p.xy[0, 0].cpu().numpy(),
                            "keys": edges.cpu().numpy(),
                            "edge_offset": p.edge_offsets[0, 0].cpu().numpy()}
                for name, value in previous.items():
                    outputs[name].append(value)
    finally:
        model.train(prior_training)
    return {name: np.stack(values) for name, values in outputs.items()}


def evaluate_heldout(rows, predict, *, mode="human"):
    """Compute test-only macro-mapset cursor error and edge counts.

    Each row supplies npz path metadata or an episode mapping under `episode`.
    Guard content duplicates even if replay IDs differ. No network or scoring.
    """
    enriched = []
    for row in rows:
        ep = row["episode"] if "episode" in row else read_episode(row["path"])
        if mode == "human" and bool(ep.get("is_synthetic", False)):
            raise ValueError("Synthetic NPZ is not human provenance")
        merged = dict(row)
        aliases = {"player_id": "player_id", "beatmapset_id": "mapset_id",
                   "beatmap_md5": "map_hash", "map_family_id": "map_group_id"}
        for field, canonical in aliases.items():
            value = ep.get(field)
            declared = row.get(canonical, row.get(field))
            if value not in (None, "", 0, "0", -1, "-1"):
                if declared is not None and str(declared) != str(value):
                    raise ValueError(f"Manifest disagrees with episode {field}")
                merged[canonical] = value
        enriched.append({**merged, "episode": ep, "episode_hash": fingerprint(ep)})
    test = audit_holdout(enriched, mode=mode)
    by_map = defaultdict(list)
    for row in test:
        ep = row["episode"]
        # Prediction callback receives only model-side inputs, never human targets.
        report = score_episode(ep, predict({"features": ep["features"]}),
                               initial_keys=row.get("initial_keys"))
        by_map[str(row.get("mapset_id", row.get("beatmapset_id")))].append(report)
    reports = [r for one_map in by_map.values() for r in one_map]
    return {
        "status": "synthetic_smoke_only" if mode == "synthetic" else "heldout_human_imitation",
        "gameplay_score": None,
        "cursor_units": "normalized_xy (x/512,y/384)",
        "matched_edge_offset_mae": (
            sum(r["matched_edge_offset_mae"] * r["matched_edges"] for r in reports
                if r["matched_edges"]) / matched if (matched := sum(r["matched_edges"] for r in reports))
            else None
        ),
        "matched_edges": matched,
        "test_episodes": len(test),
        "test_mapsets": len(by_map),
        "test_players": len({str(row["player_id"]) for row in test}),
        "valid_frames": sum(r["valid_frames"] for r in reports),
        "macro_mapset_cursor_distance": float(np.mean([
            np.mean([r["cursor_distance_mean"] for r in one_map]) for one_map in by_map.values()
        ])),
        "press_exact_frame": _prf(*(sum(r["press_exact_frame"][k] for r in reports)
                                   for k in ("tp", "fp", "fn"))),
        "release_exact_frame": _prf(*(sum(r["release_exact_frame"][k] for r in reports)
                                     for k in ("tp", "fp", "fn"))),
    }


def main(argv=None):
    """CLI for a local checkpoint and explicit train/val/test provenance manifest."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="JSON array with split, source_type, path, replay_id, player_id, mapset_id")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true", help="Mark all results as smoke only")
    parser.add_argument("--map-only", action="store_true",
                        help="Assert features come from map/time, not a human action trace")
    args = parser.parse_args(argv)
    if not args.map_only:
        parser.error("CLI supports only declared exogenous --map-only features")
    import torch

    from ..model import GRUPolicy, MLPPolicy

    try:
        rows = json.loads(args.manifest.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("Manifest must be an array of episode records")
        rows = [{**row, "path": args.manifest.parent / row["path"]} for row in rows]
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        label = "synthetic_non_gameplay" if args.synthetic else "user_supplied_npz"
        if checkpoint.get("dataset_label") != label:
            raise ValueError("Checkpoint is not from the specified data mode")
        known = checkpoint.get("episode_fingerprints")
        if not args.synthetic:
            if not isinstance(known, dict) or set(known) != {"train", "val"}:
                raise ValueError("Human evaluation requires the checkpoint's train/val episode fingerprints")
            for part in ("train", "val"):
                actual = sorted(fingerprint(read_episode(row["path"])) for row in rows
                                if row.get("split") == part or
                                (part == "val" and row.get("split") == "validation"))
                if not actual or actual != sorted(known[part]):
                    raise ValueError(f"{part} entries do not match checkpoint provenance")
        factory = {"gru": GRUPolicy, "mlp": MLPPolicy}[checkpoint["model_kind"]]
        model = factory(checkpoint["input_dim"], hidden_dim=checkpoint["hidden_dim"])
        model.load_state_dict(checkpoint["model_state"])
        torch.set_num_threads(1)
        result = evaluate_heldout(rows, lambda e: rollout(model, e, map_only=True, legal_edges=True),
                                  mode="synthetic" if args.synthetic else "human")
    except (KeyError, ValueError, OSError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
