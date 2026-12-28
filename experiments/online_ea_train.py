import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import SequentialSampler

ROOT = Path("/mnt/c/neuroai-track2")
DATA = ROOT / "online-ea-v1"
REPORT = ROOT / "online-ea-training-v1"
MODELS = Path.home() / "neuroai-track2/online-ea-training-v1"

sys.path.insert(0, str(ROOT / "duration100-v1"))
sys.path.insert(0, str(ROOT / "official-competition"))
import duration100_experiment as base
from benchmark_utils.metrics import balanced_accuracy, group_scores

SCORE = "val/bal_acc_stream_mean"


def segment_key(segment):
    return (
        str(segment.timeline),
        float(segment.start),
        float(segment.duration),
    )


class AlignedCollate:
    def __init__(self, loader, path):
        self.original_collate = loader.collate_fn
        segments = loader.dataset.segments
        keys = [segment_key(s) for s in segments]
        assert len(set(keys)) == len(keys), (
            "Duplicate segment keys; stopped to avoid misalignment."
        )
        self.lookup = {key: i for i, key in enumerate(keys)}

        with np.load(path) as z:
            self.neuro = torch.from_numpy(z["neuro"].copy())
            self.target = z["target"].copy()
            self.stream = z["stream"].copy()
            self.subject = z["subject"].copy()

        assert self.neuro.shape == (len(segments), 41, 480)
        assert torch.isfinite(self.neuro).all()

    def __call__(self, samples):
        batch = self.original_collate(samples)
        indices = np.array([
            self.lookup[segment_key(s)] for s in batch.segments
        ], dtype=np.int64)

        # 每批检查标签和分组，防止窗口与对齐结果错配。
        np.testing.assert_array_equal(
            batch.data["target"].argmax(1).cpu().numpy(),
            self.target[indices],
        )
        np.testing.assert_array_equal(
            batch.data["stream_id"].cpu().numpy().reshape(-1),
            self.stream[indices],
        )
        np.testing.assert_array_equal(
            batch.data["subject_id"].cpu().numpy().reshape(-1),
            self.subject[indices],
        )

        batch.data["neuro"] = self.neuro[
            torch.from_numpy(indices)
        ].clone()
        return batch


def official_score(y, pred, groups):
    scores = group_scores(
        balanced_accuracy, y, pred,
        np.asarray(groups, dtype=str),
    )
    assert np.isfinite(scores).all()
    return float(scores.mean())


class EAExperiment(base.DurationExperiment):
    ea_split: int

    def prepare_pl_module(self, train_loader, val_loader=None):
        # 与原实验完全相同地构建模型，再核对初始化。
        super().prepare_pl_module(train_loader, val_loader)
        name = Path(self.report_dir).name
        old = json.loads(
            (ROOT / "kernel32-v1" / name / "initialization.json")
            .read_text()
        )
        new = json.loads(
            (Path(self.report_dir) / "initialization.json").read_text()
        )
        assert new["parameter_count"] == 4963
        assert new["state_sha256"] == old["state_sha256"], (
            "Initial weights differ from baseline."
        )
        print("INITIAL WEIGHTS MATCH BASELINE", flush=True)

    def fit(self, trainer, train_loader, valid_loader):
        split = self.ea_split
        assert isinstance(valid_loader.sampler, SequentialSampler)
        assert not valid_loader.drop_last

        # 保留现有DataLoader和采样器，仅在组装批次时替换脑电。
        # 对齐已按官方顺序预计算，随机训练批次不会更新EA状态。
        assert not train_loader.persistent_workers
        assert not valid_loader.persistent_workers

        train_loader.collate_fn = AlignedCollate(
            train_loader, DATA / f"split{split}/train_aligned.npz"
        )
        valid_loader.collate_fn = AlignedCollate(
            valid_loader, DATA / f"split{split}/val_aligned.npz"
        )

        # 原有CurveAudit也会使用新的collate_fn，
        # 所以训练集评估与验证集均使用对齐输入。
        super().fit(trainer, train_loader, valid_loader)

        # 固定评估第100轮，不根据验证分数重新选epoch。
        checkpoint = self.infra.uid_folder() / "epoch_100.ckpt"
        assert checkpoint.exists(), checkpoint
        state = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )["state_dict"]
        weights = {
            k.removeprefix("model."): v
            for k, v in state.items() if k.startswith("model.")
        }
        self._brain_module.model.load_state_dict(weights, strict=True)
        module = self._brain_module
        module.eval()

        probs, labels, streams, subjects = [], [], [], []
        with torch.inference_mode():
            for batch in valid_loader:
                batch = batch.to(module.device)
                logits = module.model_forward(batch)
                probs.append(logits.softmax(1).cpu().numpy())
                labels.append(
                    batch.data["target"].argmax(1).cpu().numpy()
                )
                streams.append(
                    batch.data["stream_id"].cpu().numpy().reshape(-1)
                )
                subjects.append(
                    batch.data["subject_id"].cpu().numpy().reshape(-1)
                )

        probability = np.concatenate(probs)
        y = np.concatenate(labels)
        stream = np.concatenate(streams)
        subject = np.concatenate(subjects)

        with np.load(
            ROOT / f"ensemble100-check/split{split}_predictions.npz"
        ) as z:
            assert np.array_equal(y, z["target"].reshape(-1))
            assert np.array_equal(stream, z["stream"].reshape(-1))
            assert np.array_equal(subject, z["subject"].reshape(-1))
            # probability按种子33、34、35、36、37排列。
            baseline_probability = z["probability"][0].copy()

        meta = pd.read_csv(
            ROOT
            / f"official-metric-check/split{split}_window_metadata.csv"
        )
        assert np.array_equal(meta.stream_id.to_numpy(), stream)
        assert np.array_equal(meta.subject_id.to_numpy(), subject)
        groups = np.asarray(
            meta[["subject", "session", "interface"]]
            .astype(str).to_numpy(),
            dtype=str,
        )

        pred = probability.argmax(1)
        old = official_score(y, baseline_probability.argmax(1), groups)
        new = official_score(y, pred, groups)

        curve = pd.read_csv(Path(self.report_dir) / "curve.csv")
        recorded = float(
            curve.loc[curve.epoch == 100, SCORE].iloc[0]
        )
        reproduced = float(
            group_scores(balanced_accuracy, y, pred, stream).mean()
        )
        assert abs(recorded - reproduced) < 1e-5, (
            recorded, reproduced
        )

        np.savez_compressed(
            Path(self.report_dir) / "validation_predictions.npz",
            target=y,
            stream=stream,
            subject=subject,
            probability=probability,
        )
        base.save_json(
            Path(self.report_dir) / "official_score.json",
            {
                "split": split,
                "seed": self.seed,
                "epoch": 100,
                "baseline_single_model": old,
                "online_ea_single_model": new,
                "change_pp": 100 * (new - old),
            },
        )
        print(
            f"\nOFFICIAL SCORE: baseline={100*old:.3f}% "
            f"onlineEA={100*new:.3f}% "
            f"change={100*(new-old):+.3f} pp",
            flush=True,
        )


def summarize():
    rows = []
    for split in (1, 2, 3):
        folder = REPORT / f"split{split}_seed33"
        if (folder / "DONE.json").exists():
            rows.append(json.loads(
                (folder / "official_score.json").read_text()
            ))
    if rows:
        frame = pd.DataFrame(rows)
        frame.to_csv(REPORT / "screening_summary.csv", index=False)
        print("\nSCREENING RESULTS:")
        print(frame.to_string(index=False))
        print("\nMEANS:")
        print(frame[[
            "baseline_single_model",
            "online_ea_single_model",
            "change_pp",
        ]].mean().to_string())


def main():
    assert torch.cuda.is_available(), "CUDA unavailable."
    REPORT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    configurations = []
    for split in (1, 2, 3):
        name = f"split{split}_seed33"
        source = ROOT / "kernel32-v1" / name
        assert (source / "DONE.json").exists()

        audit = json.loads(
            (DATA / f"split{split}/audit.json").read_text()
        )
        for section in ("train", "val"):
            for check in (
                "session_reset_check",
                "future_perturbation_check",
                "finite_output_check",
            ):
                assert audit[section][check] is True

        cfg = json.loads((source / "resolved_config.json").read_text())
        assert cfg["seed"] == 33
        assert cfg["trainer_config"]["n_epochs"] == 100
        assert cfg["trainer_config"]["patience"] >= 100
        assert cfg["delete_checkpoints_on_exit"] is False
        assert cfg["pretrained_weights_fname"] is None
        configurations.append((split, name, cfg))

    base.save_json(REPORT / "protocol.json", {
        "experiment": "Online EA screening with kernel32 EEGNet",
        "splits": [1, 2, 3],
        "seeds": [33],
        "epochs": 100,
        "primary": "Official grouped validation score at epoch100",
        "comparison": "Same-split, same-seed baseline single model",
        "test_scoring": False,
        "note": "Screening only; not a completed 15-run comparison",
        "alignment": json.loads((DATA / "protocol.json").read_text()),
    })

    for split, name, cfg in configurations:
        report = REPORT / name
        report.mkdir(parents=True, exist_ok=True)
        if (report / "DONE.json").exists():
            print("SKIP completed:", name, flush=True)
            continue

        cfg.pop("wandb", None)
        # ONLINE_EA_SAFE_DATA_LOADING_V1
        # 主进程加载，确保修改后的collate_fn立即生效。
        cfg["data"]["num_workers"] = 0
        cfg["data"]["persistent_workers"] = False
        cfg["data"]["prefetch_factor"] = None
        cfg["ea_split"] = split
        cfg["report_dir"] = str(report)
        cfg["infra"]["folder"] = str(MODELS / name)
        cfg["infra"]["cluster"] = None
        cfg["infra"]["mode"] = "force"
        base.save_json(report / "resolved_config.json", cfg)

        print(f"\n===== ONLINE EA TRAIN: {name} =====", flush=True)
        experiment = EAExperiment(**cfg)
        base.save_json(report / "model_location.json", {
            "folder": str(experiment.infra.uid_folder())
        })
        experiment.run()

        curve = pd.read_csv(report / "curve.csv")
        assert curve.epoch.tolist() == list(range(1, 101))
        assert curve[SCORE].notna().all()
        assert (report / "official_score.json").exists()
        base.save_json(report / "DONE.json", {
            "epochs_completed": 100,
            "parameter_count": 4963,
        })
        summarize()

        del experiment
        gc.collect()
        torch.cuda.empty_cache()

    summarize()
    print("\nONLINE EA 3-SPLIT SCREENING COMPLETE")
    print(REPORT / "screening_summary.csv")


if __name__ == "__main__":
    main()
