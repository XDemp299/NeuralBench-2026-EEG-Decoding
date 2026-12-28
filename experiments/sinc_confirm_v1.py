#!/usr/bin/env python3
"""Confirm the shortlisted Sinc recipe: reuse seeds 33/34; train 35/36/37.

Exactly nine new runs on the existing three 6/2/2 splits, with lr=0.001,
50 fixed epochs, and the identical architecture and training implementation.
No test-set scoring. Five-seed Sinc is the primary endpoint; a fixed 50/50
Sinc/EEGNet probability blend is a secondary comparison, not a new grid.
"""
import argparse
import copy
import importlib.metadata
import importlib.util
import inspect
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch

SEEDS = (33, 34, 35, 36, 37)
NEW_SEEDS = (35, 36, 37)
LR = 0.001
SCREEN_HASH = "67b1e94f7027114718d53bd857013e59844bc9721ad3b3c8399f4fb5df1c27b1"


def load_base(root):
    import hashlib
    source = root / "sinc-screen-v1/sinc_screen_v1.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != SCREEN_HASH:
        raise RuntimeError("The archived screening script differs from the reviewed version.")
    spec = importlib.util.spec_from_file_location("sinc_frozen_screen", source)
    base = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base
    spec.loader.exec_module(base)
    base.require(base.read_json(root / "sinc-screen-v1/protocol.json") == base.PROTOCOL,
                 "Screening protocol differs from its archived implementation.")
    return base


def read_prediction(base, folder, baseline, groups, verify_weights=True):
    done = base.read_json(folder / "DONE.json")
    config = base.read_json(folder / "config.json")
    score = base.read_json(folder / "score.json")
    base.require(done["fingerprint"] == base.digest_json(config), "Run fingerprint differs.")
    path = folder / "validation_predictions.npz"
    base.require(done["predictions_sha256"] == base.digest_file(path), "Predictions changed.")
    if verify_weights:
        base.require(done["weights_sha256"] == base.digest_file(Path(score["checkpoint"])),
                     "Checkpoint differs from the completed run.")
    data = base.load_npz(path)
    for key in ("target", "stream", "subject"):
        np.testing.assert_array_equal(data[key], baseline[key].reshape(-1))
    np.testing.assert_array_equal(data["groups"], groups)
    base.require(score["learning_rate"] == LR and score["epoch"] == 50,
                 "Unexpected selected recipe.")
    base.require(config["protocol"]["model"] == base.MODEL, "Architecture changed.")
    return data, config, score


def make_summary(base, metric, report, records):
    individual, by_seed, by_split = [], [], []
    ensemble_cells = {name: [] for name in ("eegnet5", "screen_sinc2", "new_sinc3", "sinc5", "blend50")}
    new_gain_by_split = []
    all_gains, new_gains = [], []
    model_manifest = []
    for split in (1, 2, 3):
        item = records[split]
        y, groups, baseline = item["target"], item["groups"], item["baseline"]
        sinc = item["sinc"]
        for seed in SEEDS:
            si = base.cells(metric, y, sinc[seed], groups)
            ei = base.cells(metric, y, baseline[seed - 33], groups)
            gain = float(100 * (si.mean() - ei.mean()))
            individual.append(dict(
                split=split, seed=seed, reused_screen_seed=seed not in NEW_SEEDS,
                sinc=float(si.mean()), eegnet=float(ei.mean()), gain_pp=gain,
                cell_count=len(si),
            ))
            all_gains.extend((100 * (si - ei)).tolist())
            if seed in NEW_SEEDS:
                new_gains.extend((100 * (si - ei)).tolist())
            if "checkpoints" in item:
                model_manifest.append(dict(split=split, seed=seed, checkpoint=item["checkpoints"][seed]))
        new_gain_by_split.append(float(np.mean([
            row["gain_pp"] for row in individual
            if row["split"] == split and row["seed"] in NEW_SEEDS
        ])))
        e5 = baseline.mean(0)
        s2 = np.mean([sinc[seed] for seed in (33, 34)], axis=0)
        s3 = np.mean([sinc[seed] for seed in NEW_SEEDS], axis=0)
        s5 = np.mean([sinc[seed] for seed in SEEDS], axis=0)
        probabilities = dict(eegnet5=e5, screen_sinc2=s2, new_sinc3=s3,
                             sinc5=s5, blend50=0.5 * s5 + 0.5 * e5)
        row = dict(split=split, cells=len(np.unique(groups, axis=0)))
        for name, probability in probabilities.items():
            scores = base.cells(metric, y, probability, groups)
            ensemble_cells[name].extend(scores.tolist())
            row[name] = float(scores.mean())
        row["sinc5_gain_pp"] = 100 * (row["sinc5"] - row["eegnet5"])
        row["new_seed_paired_gain_pp"] = new_gain_by_split[-1]
        by_split.append(row)
    for seed in SEEDS:
        rows = [row for row in individual if row["seed"] == seed]
        count = sum(row["cell_count"] for row in rows)
        si = sum(row["cell_count"] * row["sinc"] for row in rows) / count
        ei = sum(row["cell_count"] * row["eegnet"] for row in rows) / count
        by_seed.append(dict(seed=seed, reused_screen_seed=seed not in NEW_SEEDS,
                            sinc=si, eegnet=ei, gain_pp=100 * (si - ei)))
    ensembles = []
    reference = float(np.mean(ensemble_cells["eegnet5"]))
    for name, scores in ensemble_cells.items():
        ensembles.append(dict(
            method=name, pooled_cell_score=float(np.mean(scores)),
            gain_vs_eegnet5_pp=float(100 * (np.mean(scores) - reference)),
            improved_splits=int(sum(row[name] > row["eegnet5"] for row in by_split)),
        ))
    e5_result = next(row for row in ensembles if row["method"] == "sinc5")
    new_mean_gain = float(np.mean(new_gains))
    new_improved_splits = int(sum(value > 0 for value in new_gain_by_split))
    passes = (e5_result["gain_vs_eegnet5_pp"] >= 0.5
              and e5_result["improved_splits"] >= 2
              and new_mean_gain >= 0.5 and new_improved_splits >= 2)
    decision = dict(
        status="CONFIRMED_FOR_PACKAGING" if passes else "CONFIRMATION_BELOW_GATE",
        primary_method="sinc5", learning_rate=LR, epochs=50, seeds=list(SEEDS),
        eegnet5_validation=reference,
        sinc5_validation=e5_result["pooled_cell_score"],
        sinc5_gain_pp=e5_result["gain_vs_eegnet5_pp"],
        sinc5_improved_splits=e5_result["improved_splits"],
        additional_seed_paired_mean_gain_pp=new_mean_gain,
        additional_seed_improved_splits=new_improved_splits,
        all_seed_paired_mean_gain_pp=float(np.mean(all_gains)),
        completed_additional_training_runs=9, reused_screen_runs=6,
        official_cell_count=len(ensemble_cells["eegnet5"]),
        test_scoring=False,
        interpretation=(
            "Additional seeds check training randomness on the same development participants. "
            "They are not new independent subjects or an official sealed score. "
            "The architecture and optimization recipe differ from EEGNet."
        ),
        next_action=(
            "Prepare a submission candidate after checking the deployment training split."
            if passes else
            "Preserve the screening candidate; do not launch automatic further training."
        ),
    )
    report.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(individual).to_csv(report / "paired_runs.csv", index=False)
    pd.DataFrame(by_seed).to_csv(report / "seed_summary.csv", index=False)
    pd.DataFrame(by_split).to_csv(report / "split_summary.csv", index=False)
    pd.DataFrame(ensembles).to_csv(report / "ensemble_summary.csv", index=False)
    base.write_json(report / "decision.json", decision)
    base.write_json(report / "model_locations.json", model_manifest)
    print("\nFIVE-SEED CONFIRMATION (scores are fractions, gains are percentage points)")
    print(pd.DataFrame(ensembles).to_string(index=False))
    print(f"\nAdditional-seed paired mean gain: {new_mean_gain:+.3f} pp")
    print(f"Improved splits for additional seeds: {new_improved_splits}/3")
    print(decision["status"])
    print(f"Results: {report}", flush=True)
    return decision


def self_test(base, root):
    metric = base.official_metrics(root)
    records = {}
    for split in (1, 2, 3):
        old = base.load_npz(root / f"ensemble100-check/split{split}_predictions.npz")
        meta = pd.read_csv(root / f"official-metric-check/split{split}_window_metadata.csv")
        groups = np.asarray(meta[["subject", "session", "interface"]].astype(str), dtype=str)
        records[split] = dict(target=old["target"], groups=groups, baseline=old["probability"],
                              sinc={seed: old["probability"][seed - 33] for seed in SEEDS})
    with tempfile.TemporaryDirectory(prefix="sinc-confirm-test-") as temp:
        decision = make_summary(base, metric, Path(temp), records)
        base.require(abs(decision["sinc5_gain_pp"]) < 1e-10, "Equal models should have zero gain.")
        base.require(abs(decision["additional_seed_paired_mean_gain_pp"]) < 1e-10,
                     "Equal additional seeds should have zero gain.")
        base.require(decision["status"] == "CONFIRMATION_BELOW_GATE", "False advancement.")
        for item in records.values():
            item["sinc"] = {seed: np.eye(3)[item["target"]] for seed in SEEDS}
        decision = make_summary(base, metric, Path(temp), records)
        base.require(decision["sinc5_validation"] == 1.0, "Perfect predictions scored incorrectly.")
        base.require(decision["status"] == "CONFIRMED_FOR_PACKAGING", "Positive advancement failed.")
    print("CONFIRMATION SELF TEST PASSED: reused scoring, paired seeds, aggregation, decision gates")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/mnt/c/neuroai-track2"))
    parser.add_argument("--screen-work", type=Path, default=Path.home() / "neuroai-track2/sinc-screen-v1")
    parser.add_argument("--work", type=Path, default=Path.home() / "neuroai-track2/sinc-confirm-v1")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    base = load_base(args.root)
    base.configure_torch()
    if args.self_test:
        self_test(base, args.root)
        return
    base.require(sys.platform.startswith("linux") and torch.cuda.is_available(),
                 "Use the Ubuntu/WSL environment with CUDA.")
    root, screen = args.root, args.root / "sinc-screen-v1"
    report = root / "sinc-confirm-v1"
    report.mkdir(parents=True, exist_ok=True)
    args.work.mkdir(parents=True, exist_ok=True)
    original_environment = base.read_json(screen / "environment.json")
    current = dict(
        python=platform.python_version(), torch=torch.__version__,
        braindecode=importlib.metadata.version("braindecode"),
        neuralbench=importlib.metadata.version("neuralbench"), numpy=np.__version__,
        gpu=torch.cuda.get_device_name(0), script_sha256=SCREEN_HASH,
        model_source_sha256=base.digest_file(inspect.getfile(base.SincShallowNet)),
        metric_sha256=base.digest_file(root / "official-competition/benchmark_utils/metrics.py"),
    )
    base.require(current == original_environment, "Environment differs from the completed screen.")
    original_protocol = copy.deepcopy(base.PROTOCOL)
    protocol = copy.deepcopy(original_protocol)
    protocol.update(
        version="sinc-confirm-v1.0", seeds=list(SEEDS), new_training_seeds=list(NEW_SEEDS),
        reused_screen_seeds=[33, 34], learning_rates=[LR],
        primary_method="five-seed Sinc probability mean", secondary_method="fixed 50/50 Sinc/EEGNet",
        fusion_sinc_weights=[0.5, 1.0],
        advancement=dict(
            sinc5_min_gain_pp=0.5, sinc5_min_improved_splits=2,
            additional_seed_paired_min_gain_pp=0.5, additional_seed_min_improved_splits=2),
        interpretation="Seed robustness on existing development splits; not independent confirmation subjects.",
    )
    base.PROTOCOL = protocol
    environment = dict(current, confirmation_script_sha256=base.digest_file(Path(__file__)))
    base.lock_json(report / "protocol.json", protocol)
    base.lock_json(report / "environment.json", environment)
    shutil.copy2(Path(__file__), report / "sinc_confirm_v1.py")
    metric = base.official_metrics(root)
    records = {}
    print("CONFIRM: 9 new runs; reuse 6 completed runs; lr=0.001; 50 epochs; no test scoring.", flush=True)
    for split in (1, 2, 3):
        data, baseline, groups, train_groups, data_digest = base.prepare_split(
            root, args.screen_work, report, split)
        base.require(base.digest_json(base.read_json(screen / f"split{split}_data.json")) == data_digest,
                     "Raw data differs from screening data.")
        item = dict(target=data["val_y"], groups=groups, baseline=baseline["probability"],
                    sinc={}, checkpoints={})
        for seed in SEEDS:
            folder = (screen if seed not in NEW_SEEDS else report) / base.run_name(split, seed, LR)
            if seed in NEW_SEEDS:
                base.train_one(root, args.work, report, metric, split, seed, LR,
                               data, baseline, groups, train_groups, data_digest, environment)
            prediction, config, score = read_prediction(base, folder, baseline, groups)
            expected_protocol = original_protocol if seed not in NEW_SEEDS else protocol
            base.require(config["protocol"] == expected_protocol, "Training recipe changed.")
            base.require(config["data_digest"] == data_digest, "Run used different raw data.")
            item["sinc"][seed] = prediction["probability"]
            item["checkpoints"][seed] = score["checkpoint"]
            if seed not in NEW_SEEDS:
                print(f"REUSE completed split{split} seed{seed}; no retraining", flush=True)
        records[split] = item
        del data
    make_summary(base, metric, report, records)
    print("ALL 9 SINC CONFIRMATION RUNS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
