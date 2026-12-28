import copy
import gc
import json
from pathlib import Path

import pandas as pd
import torch

import duration100_experiment as base

BASELINE = Path("/mnt/c/neuroai-track2/duration100-v1")
REPORT = Path("/mnt/c/neuroai-track2/wider100-v1")
MODELS = Path.home() / "neuroai-track2/wider100-v1"
SCORE = "val/bal_acc_stream_mean"


def summarize():
    rows = []
    for folder in sorted(REPORT.glob("split*_seed*")):
        if not (folder / "DONE.json").exists():
            continue
        original = pd.read_csv(BASELINE / folder.name / "curve.csv")
        wider = pd.read_csv(folder / "curve.csv")
        for endpoint in (33, 66, 100):
            a = original[original.epoch.between(endpoint - 4, endpoint)]
            b = wider[wider.epoch.between(endpoint - 4, endpoint)]
            rows.append({
                "run": folder.name,
                "split": int(folder.name.split("_")[0][5:]),
                "epoch": endpoint,
                "baseline_val": a[SCORE].mean(),
                "wider_val": b[SCORE].mean(),
                "change_pp": 100 * (b[SCORE].mean() - a[SCORE].mean()),
                "baseline_train": a["train_eval/bal_acc_stream_mean"].mean(),
                "wider_train": b["train_eval/bal_acc_stream_mean"].mean(),
                "baseline_val_loss": a["val/loss"].mean(),
                "wider_val_loss": b["val/loss"].mean(),
            })
    if rows:
        result = pd.DataFrame(rows)
        result.to_csv(REPORT / "paired_summary.csv", index=False)
        print("\nMean paired changes, percentage points:")
        print(result.groupby("epoch")["change_pp"].mean().to_string())


def main():
    assert torch.cuda.is_available(), "CUDA unavailable."
    configurations = []

    for split in (1, 2, 3):
        for seed in (33, 34, 35, 36, 37):
            name = f"split{split}_seed{seed}"
            folder = BASELINE / name
            assert (folder / "DONE.json").exists(), name
            curve = pd.read_csv(folder / "curve.csv")
            assert curve.epoch.tolist() == list(range(1, 101))
            assert curve[SCORE].notna().all()

            cfg = json.loads((folder / "resolved_config.json").read_text())
            assert cfg["seed"] == seed
            assert cfg["brain_model_config"]["name"] == "EEGNet"
            assert cfg["brain_model_config"]["kwargs"] == {"drop_prob": 0.25}
            assert cfg["pretrained_weights_fname"] is None
            assert cfg["trainer_config"]["n_epochs"] == 100
            configurations.append((name, cfg))

    REPORT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    base.save_json(REPORT / "protocol.json", {
        "intervention": "EEGNet convolution width doubled",
        "baseline_model": {"F1": 8, "D": 2, "F2": 16},
        "wider_model": {"F1": 16, "D": 2, "F2": 32},
        "baseline": str(BASELINE),
        "epochs": 100,
        "primary": "Mean validation score over epochs 62-66",
        "secondary": "Epochs 96-100 and train/validation curves",
        "test_scoring": False,
        "initialization": "Matched seeds; different parameter shapes",
    })

    for index, (name, original_cfg) in enumerate(configurations, 1):
        report = REPORT / name
        report.mkdir(parents=True, exist_ok=True)
        if (report / "DONE.json").exists():
            print(f"Already completed: {name}", flush=True)
            continue

        cfg = copy.deepcopy(original_cfg)
        cfg["report_dir"] = str(report)
        cfg["infra"]["folder"] = str(MODELS / name)
        cfg["infra"]["cluster"] = None
        cfg["infra"]["mode"] = "force"
        cfg["brain_model_config"]["kwargs"].update({
            "F1": 16,
            "D": 2,
            "F2": 32,
        })
        base.save_json(report / "resolved_config.json", cfg)

        print(f"\n===== WIDER MODEL {index}/15: {name} =====", flush=True)
        experiment = base.DurationExperiment(**cfg)
        base.save_json(report / "model_location.json", {
            "folder": str(experiment.infra.uid_folder())
        })
        experiment.run()

        initialization = json.loads(
            (report / "initialization.json").read_text()
        )
        assert initialization["parameter_count"] > 2483
        print("Wider model parameters:",
              initialization["parameter_count"], flush=True)

        curve = pd.read_csv(report / "curve.csv")
        assert curve.epoch.tolist() == list(range(1, 101))
        assert curve[SCORE].notna().all()
        base.save_json(report / "DONE.json", {
            "epochs_completed": 100,
            "parameter_count": initialization["parameter_count"],
        })
        summarize()
        del experiment
        gc.collect()
        torch.cuda.empty_cache()

    summarize()
    print("\nALL 15 WIDER MODEL RUNS COMPLETE", flush=True)
    print(REPORT / "paired_summary.csv")


if __name__ == "__main__":
    main()
