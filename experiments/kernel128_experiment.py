import copy
import gc
import json
from pathlib import Path

import pandas as pd
import torch

import duration100_experiment as base
import wider100_experiment as previous

BASELINE = Path("/mnt/c/neuroai-track2/wider100-v1")
REPORT = Path("/mnt/c/neuroai-track2/kernel128-v1")
MODELS = Path.home() / "neuroai-track2/kernel128-v1"
SCORE = "val/bal_acc_stream_mean"


def summarize():
    # Reuse the verified paired-summary calculation.
    previous.BASELINE = BASELINE
    previous.REPORT = REPORT
    previous.summarize()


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

            cfg = json.loads(
                (folder / "resolved_config.json").read_text()
            )
            assert cfg["seed"] == seed
            assert cfg["brain_model_config"]["name"] == "EEGNet"
            assert cfg["brain_model_config"]["kwargs"] == {
                "drop_prob": 0.25,
                "F1": 16,
                "D": 2,
                "F2": 32,
            }
            assert cfg["trainer_config"]["n_epochs"] == 100
            assert cfg["pretrained_weights_fname"] is None

            initialization = json.loads(
                (folder / "initialization.json").read_text()
            )
            assert initialization["parameter_count"] == 5475
            configurations.append((name, cfg))

    REPORT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    base.save_json(REPORT / "protocol.json", {
        "intervention": "First temporal kernel length: 64 to 128",
        "baseline": str(BASELINE),
        "model": {"F1": 16, "D": 2, "F2": 32, "drop_prob": 0.25},
        "sampling_rate_hz": 120,
        "epochs": 100,
        "primary": "Mean validation score over epochs 62-66",
        "secondary": "Epochs 96-100 and train/validation curves",
        "test_scoring": False,
        "pairing": "Same splits and seeds; parameter shapes differ",
        "limitation": "Longer kernel also increases parameter count",
    })

    for index, (name, original_cfg) in enumerate(configurations, 1):
        report = REPORT / name
        report.mkdir(parents=True, exist_ok=True)

        if (report / "DONE.json").exists():
            print(f"Already completed: {name}", flush=True)
            continue

        cfg = copy.deepcopy(original_cfg)
        cfg["brain_model_config"]["kwargs"]["kernel_length"] = 128
        cfg["report_dir"] = str(report)
        cfg["infra"]["folder"] = str(MODELS / name)
        cfg["infra"]["cluster"] = None
        cfg["infra"]["mode"] = "force"
        base.save_json(report / "resolved_config.json", cfg)

        print(
            f"\n===== KERNEL 128: {index}/15, {name} =====",
            flush=True,
        )
        experiment = base.DurationExperiment(**cfg)
        base.save_json(report / "model_location.json", {
            "folder": str(experiment.infra.uid_folder())
        })
        experiment.run()

        initialization = json.loads(
            (report / "initialization.json").read_text()
        )
        assert initialization["parameter_count"] > 5475
        print(
            "Parameter count:",
            initialization["parameter_count"],
            flush=True,
        )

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
    print("\nALL 15 KERNEL-128 RUNS COMPLETE", flush=True)
    print(REPORT / "paired_summary.csv")


if __name__ == "__main__":
    main()
