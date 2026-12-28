#!/usr/bin/env python3
"""Bounded Track 2 screen: 3 participant splits x 2 seeds x 2 learning rates.

Uses existing raw NeuralBench windows and the official grouped metric.
This is a candidate training recipe, not an exact reproduction of the
organizers' unpublished configuration. No test-set scoring or adaptation.
Run in Ubuntu: python sinc_screen_v1.py
Synthetic checks: python sinc_screen_v1.py --self-test --root <project>
"""

import argparse
import copy
import gc
import hashlib
import importlib.util
import inspect
import json
import os
import platform
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from braindecode.models import SincShallowNet
from torch.utils.data import DataLoader, TensorDataset

VERSION = "sinc-screen-v1.0"
SPLITS = (1, 2, 3)
SEEDS = (33, 34)
RATES = (0.0003, 0.001)
EPOCHS = 50
BATCH = 64
MODEL = dict(
    n_chans=41, n_outputs=3, n_times=480, sfreq=120.0,
    num_time_filters=32, time_filter_len=33, depth_multiplier=2,
    drop_prob=0.5, first_freq=5.0, min_freq=1.0, freq_stride=1.0,
    bandwidth=4.0, padding="same", pool_size=55, pool_stride=12,
)
PROTOCOL = dict(
    version=VERSION, splits=list(SPLITS), seeds=list(SEEDS),
    learning_rates=list(RATES), epochs=EPOCHS, batch_size=BATCH,
    model=MODEL, optimizer="Adam", weight_decay=0.0,
    loss="CrossEntropyLoss", label_smoothing=0.0, class_weights=False,
    gradient_clip=1.0, selection="fixed final epoch; no best-epoch selection",
    final_inference_batch_size=1,
    preprocessing="existing raw 41x480 microvolt windows at 120 Hz",
    test_scoring=False, external_data=False,
    fusion_sinc_weights=[0.0, 0.25, 0.5, 0.75, 1.0],
    advancement=dict(min_gain_pp=0.5, min_improved_splits=2),
    goal="Improve official validation score; stop expanding clear losers.",
    interpretation="Screening heuristic; not a significance test or causal ablation.",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def digest_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest_json(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def state_hash(model):
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(key.encode())
        h.update(str((a.shape, a.dtype)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def lock_json(path, value):
    if path.exists():
        require(read_json(path) == value, f"Configuration changed: {path}")
    else:
        write_json(path, value)


def save_torch(path, value):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def save_npz(path, **arrays):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def official_metrics(root):
    path = root / "official-competition/benchmark_utils/metrics.py"
    require(path.is_file(), f"Missing official metric file: {path}")
    spec = importlib.util.spec_from_file_location("sinc_official_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cells(metric, y, probability, groups):
    probability = np.asarray(probability)
    require(probability.shape == (len(y), 3), "Unexpected prediction shape.")
    require(np.isfinite(probability).all(), "Nonfinite predictions.")
    np.testing.assert_allclose(probability.sum(1), 1.0, atol=1e-5)
    result = metric.group_scores(
        metric.balanced_accuracy, y, probability.argmax(1),
        np.asarray(groups, dtype=str),
    )
    require(len(result) > 0 and np.isfinite(result).all(), "Invalid group scores.")
    return result


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_torch():
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def predict(model, x, device, batch_size=1):
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            batch = torch.as_tensor(
                x[start:start + batch_size], dtype=torch.float32, device=device
            )
            result.append(model(batch).softmax(1).cpu().numpy())
    return np.concatenate(result)


def snapshot(model, optimizer, generator, epoch, history, fingerprint):
    return dict(
        model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        optimizer=copy.deepcopy(optimizer.state_dict()), epoch=epoch,
        history=copy.deepcopy(history), fingerprint=fingerprint,
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        numpy_rng=np.random.get_state(), python_rng=random.getstate(),
        loader_rng=generator.get_state(),
    )


def restore(saved, model, optimizer, generator, fingerprint):
    require(saved["fingerprint"] == fingerprint, "Resume configuration differs.")
    model.load_state_dict(saved["model"], strict=True)
    optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["torch_rng"].cpu())
    if saved["cuda_rng"]:
        torch.cuda.set_rng_state_all([s.cpu() for s in saved["cuda_rng"]])
    np.random.set_state(saved["numpy_rng"])
    random.setstate(saved["python_rng"])
    generator.set_state(saved["loader_rng"].cpu())


def input_sources(root, split):
    return dict(
        config=root / f"kernel32-v1/split{split}_seed33/resolved_config.json",
        baseline=root / f"ensemble100-check/split{split}_predictions.npz",
        train_reference=root / f"online-ea-v1/split{split}/train_aligned.npz",
        train_meta=root / f"online-ea-v1/split{split}/train_metadata.csv",
        val_meta=root / f"official-metric-check/split{split}_window_metadata.csv",
    )


def check_data(data, baseline, train_meta, val_meta):
    require(data["train_x"].shape[1:] == (41, 480), "Wrong training input shape.")
    require(data["val_x"].shape[1:] == (41, 480), "Wrong validation input shape.")
    for part, meta in (("train", train_meta), ("val", val_meta)):
        x, y = data[f"{part}_x"], data[f"{part}_y"]
        require(len(x) == len(y) == len(meta), "Window count mismatch.")
        require(x.dtype == np.float32 and np.isfinite(x).all(), "Invalid EEG array.")
        require(set(np.unique(y)) == {0, 1, 2}, "Expected three mental commands.")
        np.testing.assert_array_equal(data[f"{part}_stream"], meta.stream_id.to_numpy())
        np.testing.assert_array_equal(data[f"{part}_subject"], meta.subject_id.to_numpy())
    train_people = set(train_meta.subject.astype(str))
    val_people = set(val_meta.subject.astype(str))
    require(len(train_people) == 6 and len(val_people) == 2, "Expected 6/2/2 split.")
    require(train_people.isdisjoint(val_people), "Participant overlap.")
    held_out = {"Dreyer2026Proteus/P04", "Dreyer2026Proteus/P09"}
    require(not (train_people | val_people) & held_out, "Held-out test participant.")
    for key, source in (("y", "target"), ("stream", "stream"), ("subject", "subject")):
        np.testing.assert_array_equal(data[f"val_{key}"], baseline[source].reshape(-1))
    require(baseline["probability"].shape == (5, len(val_meta), 3),
            "Expected five EEGNet seeds in the baseline predictions.")


def prepare_split(root, work, report, split):
    paths = input_sources(root, split)
    for path in paths.values():
        require(path.is_file(), f"Missing existing experiment input: {path}")
    source_hashes = {k: digest_file(v) for k, v in paths.items()}
    baseline = load_npz(paths["baseline"])
    train_meta = pd.read_csv(paths["train_meta"])
    val_meta = pd.read_csv(paths["val_meta"])
    cache_dir = work / "data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"split{split}_raw.npz"
    receipt_path = cache_dir / f"split{split}_receipt.json"
    if cache_path.exists() and receipt_path.exists():
        receipt = read_json(receipt_path)
        require(receipt["source_hashes"] == source_hashes, "Data source changed.")
        require(receipt["cache_sha256"] == digest_file(cache_path), "Data cache changed.")
        data = load_npz(cache_path)
        print(f"split{split}: reusing checked raw windows", flush=True)
    else:
        # Data.prepare builds the existing split definitions. Only the train
        # and validation loaders are read below; no test signals are iterated.
        from neuralbench.data import Data
        cfg = read_json(paths["config"])["data"]
        require(cfg["neuro"]["frequency"] == 120 and cfg["duration"] == 4,
                "Unexpected sampling frequency or duration.")
        require(cfg["start"] == 1 and cfg["neuro"]["scale_factor"] == 1e6,
                "Unexpected window offset or physical units.")
        require(cfg["neuro"]["scaler"] is None, "Unexpected EEG scaler.")
        cfg.update(num_workers=0, persistent_workers=False, prefetch_factor=None)
        loaders = Data(**cfg).prepare()
        data = {}
        for part in ("train", "val"):
            original = loaders[part]
            loader = DataLoader(
                original.dataset, batch_size=BATCH, shuffle=False,
                num_workers=0, drop_last=False, collate_fn=original.collate_fn,
                generator=torch.Generator().manual_seed(0),
            )
            values = {key: [] for key in ("x", "y", "stream", "subject")}
            for batch in loader:
                values["x"].append(batch.data["neuro"].cpu().numpy().copy())
                values["y"].append(batch.data["target"].argmax(1).cpu().numpy())
                for key in ("stream", "subject"):
                    values[key].append(batch.data[f"{key}_id"].cpu().numpy().reshape(-1))
            for key, arrays in values.items():
                data[f"{part}_{key}"] = np.concatenate(arrays)
            data[f"{part}_x"] = data[f"{part}_x"].astype(np.float32, copy=False)
        del loaders
        # Old EA files are used ONLY to verify row identities, never as inputs.
        with np.load(paths["train_reference"], allow_pickle=False) as z:
            for key, old in (("y", "target"), ("stream", "stream"), ("subject", "subject")):
                np.testing.assert_array_equal(data[f"train_{key}"], z[old].reshape(-1))
        check_data(data, baseline, train_meta, val_meta)
        save_npz(cache_path, **data)
        receipt = dict(source_hashes=source_hashes, cache_sha256=digest_file(cache_path))
        write_json(receipt_path, receipt)
    check_data(data, baseline, train_meta, val_meta)
    groups = np.asarray(val_meta[["subject", "session", "interface"]].astype(str), dtype=str)
    train_groups = np.asarray(train_meta[["subject", "session", "task"]].astype(str), dtype=str)
    receipt.update(
        train_windows=len(data["train_y"]), validation_windows=len(data["val_y"]),
        train_participants=sorted(train_meta.subject.unique().tolist()),
        validation_participants=sorted(val_meta.subject.unique().tolist()),
        validation_cells=len(np.unique(groups, axis=0)),
    )
    write_json(report / f"split{split}_data.json", receipt)
    print(f"split{split}: train={len(data['train_y'])}, val={len(data['val_y'])}, "
          f"official cells={receipt['validation_cells']}", flush=True)
    return data, baseline, groups, train_groups, digest_json(receipt)


def run_name(split, seed, lr):
    return f"split{split}_seed{seed}_lr{lr:.0e}"


def train_one(root, work, report, metric, split, seed, lr, data, baseline,
              groups, train_groups, data_digest, environment):
    name = run_name(split, seed, lr)
    folder, output = work / name, report / name
    folder.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    config = dict(protocol=PROTOCOL, split=split, seed=seed, learning_rate=lr,
                  data_digest=data_digest, environment=environment)
    fingerprint = digest_json(config)
    lock_json(output / "config.json", config)
    finished = output / "DONE.json"
    final_path = folder / "epoch_050.pt"
    prediction_path = output / "validation_predictions.npz"
    if finished.exists():
        done = read_json(finished)
        require(done["fingerprint"] == fingerprint, "Completed run configuration changed.")
        require(done["weights_sha256"] == digest_file(final_path), "Saved weights changed.")
        require(done["predictions_sha256"] == digest_file(prediction_path),
                "Saved predictions changed.")
        print(f"SKIP completed {name}", flush=True)
        return read_json(output / "score.json")
    started = time.monotonic()
    device = torch.device("cuda")
    seed_all(seed)
    model = SincShallowNet(**MODEL).to(device)
    init = dict(parameter_count=sum(p.numel() for p in model.parameters()),
                state_sha256=state_hash(model))
    lock_json(output / "initialization.json", init)
    init_lock = report / f"initialization_seed{seed}.json"
    lock_json(init_lock, init)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(data["train_x"]),
                      torch.from_numpy(data["train_y"].astype(np.int64))),
        batch_size=BATCH, shuffle=True, drop_last=False, num_workers=0,
        pin_memory=True, generator=generator,
    )
    loss_fn = torch.nn.CrossEntropyLoss()
    last_path = folder / "last.pt"
    start, history = 0, []
    if last_path.exists():
        saved = torch.load(last_path, map_location="cpu", weights_only=False)
        restore(saved, model, optimizer, generator, fingerprint)
        start, history = saved["epoch"], saved["history"]
        del saved
        require(0 <= start <= EPOCHS, "Invalid resume epoch.")
        print(f"RESUME {name} after epoch {start}", flush=True)
    else:
        print(f"START {name}: {init['parameter_count']} parameters", flush=True)
    for epoch in range(start + 1, EPOCHS + 1):
        model.train()
        loss_sum, count = 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            require(bool(torch.isfinite(loss)), f"Nonfinite loss in {name}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(y)
            count += len(y)
        row = dict(epoch=epoch, train_loss=loss_sum / count)
        if epoch == 1 or epoch % 5 == 0:
            val_p = predict(model, data["val_x"], device, BATCH)
            train_p = predict(model, data["train_x"], device, BATCH)
            row.update(
                val_official_batch64=float(cells(metric, data["val_y"], val_p, groups).mean()),
                train_group_score=float(cells(metric, data["train_y"], train_p, train_groups).mean()),
            )
            print(f"{name} epoch {epoch:02d}/{EPOCHS}: loss={row['train_loss']:.4f}, "
                  f"train={row['train_group_score']:.2%}, "
                  f"val={row['val_official_batch64']:.2%}", flush=True)
        history.append(row)
        if epoch % 5 == 0:
            save_torch(last_path, snapshot(model, optimizer, generator, epoch, history, fingerprint))
            pd.DataFrame(history).to_csv(output / "curve.csv", index=False)
    # Always the fixed final epoch, regardless of the validation curve.
    save_torch(final_path, dict(
        model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        epoch=EPOCHS, model_kwargs=MODEL, fingerprint=fingerprint,
    ))
    saved = torch.load(final_path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model"], strict=True)
    before = state_hash(model)
    probability = predict(model, data["val_x"], device, 1)
    repeat = predict(model, data["val_x"], device, 1)
    require(np.array_equal(probability, repeat), "Repeated batch-one inference differs.")
    require(state_hash(model) == before, "Inference modified model state.")
    batched = predict(model, data["val_x"], device, BATCH)
    new_cells = cells(metric, data["val_y"], probability, groups)
    old_cells = cells(metric, data["val_y"], baseline["probability"][seed - 33], groups)
    save_npz(prediction_path, probability=probability, target=data["val_y"],
             stream=data["val_stream"], subject=data["val_subject"],
             groups=groups, cell_scores=new_cells)
    score = dict(
        run=name, split=split, seed=seed, learning_rate=lr,
        epoch=EPOCHS, parameter_count=init["parameter_count"],
        official_validation=float(new_cells.mean()),
        eegnet_same_seed=float(old_cells.mean()),
        change_pp=float(100 * (new_cells.mean() - old_cells.mean())),
        batch1_vs_batch64_prediction_differences=int(
            np.count_nonzero(probability.argmax(1) != batched.argmax(1))),
        elapsed_seconds_this_invocation=round(time.monotonic() - started, 1),
        checkpoint=str(final_path), test_scoring=False,
    )
    write_json(output / "score.json", score)
    write_json(finished, dict(
        fingerprint=fingerprint, weights_sha256=digest_file(final_path),
        predictions_sha256=digest_file(prediction_path),
    ))
    print(f"DONE {name}: Sinc={score['official_validation']:.3%}, "
          f"EEGNet same seed={score['eegnet_same_seed']:.3%}, "
          f"change={score['change_pp']:+.3f} pp", flush=True)
    del model, optimizer, loader, saved
    gc.collect()
    torch.cuda.empty_cache()
    return score


def summarize(root, report, metric):
    run_rows, ensemble_rows, fusion_rows = [], [], []
    for lr in RATES:
        data_by_split = []
        for split in SPLITS:
            old = load_npz(root / f"ensemble100-check/split{split}_predictions.npz")
            predictions = []
            for seed in SEEDS:
                folder = report / run_name(split, seed, lr)
                run_rows.append(read_json(folder / "score.json"))
                new = load_npz(folder / "validation_predictions.npz")
                for key in ("target", "stream", "subject"):
                    np.testing.assert_array_equal(new[key], old[key].reshape(-1))
                if predictions:
                    np.testing.assert_array_equal(new["groups"], groups)
                groups = new["groups"]
                predictions.append(new["probability"])
            y = new["target"]
            sinc = np.mean(predictions, axis=0)
            eeg2 = old["probability"][:2].mean(0)
            eeg5 = old["probability"].mean(0)
            data_by_split.append((y, groups, sinc, eeg5))
            ensemble_rows.append(dict(
                learning_rate=lr, split=split,
                sinc_two_seeds=float(cells(metric, y, sinc, groups).mean()),
                eegnet_two_seeds=float(cells(metric, y, eeg2, groups).mean()),
                eegnet_five_seeds=float(cells(metric, y, eeg5, groups).mean()),
            ))
        for alpha in PROTOCOL["fusion_sinc_weights"]:
            new_cells, old_cells, fold_deltas = [], [], []
            for y, groups, sinc, eeg5 in data_by_split:
                new = cells(metric, y, alpha * sinc + (1 - alpha) * eeg5, groups)
                old = cells(metric, y, eeg5, groups)
                new_cells.extend(new.tolist())
                old_cells.extend(old.tolist())
                fold_deltas.append(float(100 * (new.mean() - old.mean())))
            gain = float(100 * (np.mean(new_cells) - np.mean(old_cells)))
            improved = int(sum(d > 0 for d in fold_deltas))
            fusion_rows.append(dict(
                learning_rate=lr, sinc_weight=alpha, official_cells=len(new_cells),
                pooled_cell_score=float(np.mean(new_cells)),
                eegnet_five_seed_score=float(np.mean(old_cells)),
                gain_pp=gain, improved_splits=improved,
                split1_gain_pp=fold_deltas[0], split2_gain_pp=fold_deltas[1],
                split3_gain_pp=fold_deltas[2],
                mean_split_gain_pp=float(np.mean(fold_deltas)),
                advance=bool(alpha > 0 and gain >= 0.5 and improved >= 2),
            ))
    pd.DataFrame(run_rows).to_csv(report / "run_scores.csv", index=False)
    pd.DataFrame(ensemble_rows).to_csv(report / "ensemble_by_split.csv", index=False)
    table = pd.DataFrame(fusion_rows).sort_values("pooled_cell_score", ascending=False)
    table.to_csv(report / "fusion_screen.csv", index=False)
    candidates = [row for row in fusion_rows if row["advance"]]
    decision = dict(
        status="ADVANCE_CANDIDATE" if candidates else "KEEP_EEGNET_NO_CLEAR_GAIN",
        best_screen_result=max(fusion_rows, key=lambda row: row["pooled_cell_score"]),
        qualifying_candidates=sorted(candidates, key=lambda row: row["pooled_cell_score"], reverse=True),
        interpretation=(
            "Exploratory validation selection only. Folds share training participants. "
            "Two seeds are a screen, not independent participant replications. "
            "Confirm shortlisted recipes before changing the submission."
        ),
        next_action=(
            "Confirm only the leading candidate with additional seeds."
            if candidates else
            "Keep the EEGNet baseline; do not expand this Sinc screen without new evidence."
        ),
    )
    write_json(report / "decision.json", decision)
    print("\nOFFICIAL-METRIC VALIDATION SCREEN (fractions; gains in percentage points)")
    print(table[["learning_rate", "sinc_weight", "pooled_cell_score",
                 "gain_pp", "improved_splits", "advance"]].to_string(index=False))
    print(f"\n{decision['status']}")
    print(f"Results: {report}")
    print("ALL 12 SINC SCREEN RUNS COMPLETE", flush=True)


def self_test(root):
    metric = official_metrics(root)
    torch.set_num_threads(2)
    seed_all(123)
    x = torch.randn(8, 41, 480) * 10.0
    y = torch.arange(8) % 3
    model = SincShallowNet(**MODEL)
    optimizer = torch.optim.Adam(model.parameters(), lr=RATES[0])
    generator = torch.Generator().manual_seed(123)

    def step():
        model.train()
        optimizer.zero_grad(set_to_none=True)
        index = torch.randperm(len(x), generator=generator)
        loss = torch.nn.functional.cross_entropy(model(x[index]), y[index])
        require(bool(torch.isfinite(loss)), "Self-test loss invalid.")
        loss.backward()
        require(all(p.grad is not None and bool(torch.isfinite(p.grad).all())
                    for p in model.parameters()), "Self-test gradients invalid.")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    step()
    with tempfile.TemporaryDirectory(prefix="sinc-check-") as tmp:
        path = Path(tmp) / "resume.pt"
        save_torch(path, snapshot(model, optimizer, generator, 1, [], "self-test"))
        step()
        expected = state_hash(model)
        restore(torch.load(path, map_location="cpu", weights_only=False),
                model, optimizer, generator, "self-test")
        step()
        require(state_hash(model) == expected, "Resume failed to reproduce the next step.")
        before = state_hash(model)
        p1 = predict(model, x.numpy(), torch.device("cpu"), 1)
        p8 = predict(model, x.numpy(), torch.device("cpu"), 8)
        np.testing.assert_allclose(p1, p8, atol=1e-6, rtol=1e-5)
        require(state_hash(model) == before, "Evaluation changed weights or BatchNorm.")
        save_torch(Path(tmp) / "weights.pt", model.state_dict())
        clone = SincShallowNet(**MODEL)
        clone.load_state_dict(torch.load(Path(tmp) / "weights.pt", weights_only=True))
        np.testing.assert_array_equal(p1, predict(clone, x.numpy(), torch.device("cpu"), 1))
    labels = np.array([0, 1, 2, 0, 1, 2])
    groups = np.array([["P1", "1", "A"]] * 3 + [["P2", "1", "A"]] * 3)
    require(np.all(cells(metric, labels, np.eye(3)[labels], groups) == 1), "Metric test.")
    chance = cells(metric, labels, np.tile([1., 0., 0.], (6, 1)), groups).mean()
    require(abs(chance - 1 / 3) < 1e-12, "Metric chance reference test.")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")
    print("SELF TEST PASSED: gradients, B=1 inference, official metric, saved weights, exact resume")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/c/neuroai-track2"))
    parser.add_argument("--work", type=Path, default=Path.home() / "neuroai-track2/sinc-screen-v1")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    configure_torch()
    if args.self_test:
        self_test(args.root)
        return
    require(sys.platform.startswith("linux"), "Run training inside Ubuntu/WSL.")
    require(torch.cuda.is_available(), "CUDA is unavailable in this Python environment.")
    root, work = args.root.resolve(), args.work.resolve()
    report = root / "sinc-screen-v1"
    work.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    metric = official_metrics(root)
    lock_json(report / "protocol.json", PROTOCOL)
    import importlib.metadata
    environment = dict(
        python=platform.python_version(), torch=torch.__version__,
        braindecode=importlib.metadata.version("braindecode"),
        neuralbench=importlib.metadata.version("neuralbench"),
        numpy=np.__version__, gpu=torch.cuda.get_device_name(0),
        script_sha256=digest_file(Path(__file__)),
        model_source_sha256=digest_file(inspect.getfile(SincShallowNet)),
        metric_sha256=digest_file(root / "official-competition/benchmark_utils/metrics.py"),
    )
    lock_json(report / "environment.json", environment)
    shutil.copy2(Path(__file__), report / "sinc_screen_v1.py")
    print("SINC SCREEN: 12 runs, 50 epochs each; final epoch only; no test scoring.")
    print("Existing EEGNet predictions are reused; this compares candidate recipes.")
    print("Training can resume from the last checkpoint (saved every 5 epochs).", flush=True)
    for split in SPLITS:
        data, baseline, groups, train_groups, data_digest = prepare_split(
            root, work, report, split
        )
        for lr in RATES:
            for seed in SEEDS:
                train_one(root, work, report, metric, split, seed, lr,
                          data, baseline, groups, train_groups, data_digest, environment)
        del data, baseline
        gc.collect()
    summarize(root, report, metric)


if __name__ == "__main__":
    main()
