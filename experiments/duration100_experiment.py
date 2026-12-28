import copy
import gc
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from lightning.pytorch.callbacks import Callback
from neuralbench.main import Experiment

SOURCE = Path(
    "/mnt/c/neuroai-track2/dropout15-results/20261106-193735"
)
REPORT = Path("/mnt/c/neuroai-track2/duration100-v1")
MODELS = Path.home() / "neuroai-track2/duration100-v1"
SEEDS = [33, 34, 35, 36, 37]
SCORE = "val/bal_acc_stream_mean"

def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

def scalar(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.numel() == 1 else None
    if isinstance(value, (int, float)):
        return float(value)
    return None

class CurveAudit(Callback):
    def __init__(self, train_loader, report):
        self.report = Path(report)
        self.rows = []
        # Separate, unshuffled loader: does not advance the training sampler.
        self.eval_loader = DataLoader(
            train_loader.dataset,
            batch_size=train_loader.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=0,
            collate_fn=train_loader.collate_fn,
            generator=torch.Generator().manual_seed(0),
        )

    def on_train_epoch_end(self, trainer, module):
        epoch = trainer.current_epoch + 1
        row = {"epoch": epoch}

        for key, value in trainer.callback_metrics.items():
            number = scalar(value)
            if number is not None:
                row[key] = number

        # Evaluate training data without dropout or BatchNorm updates.
        # Preserve random states so evaluation does not change later training.
        py_state = random.getstate()
        np_state = np.random.get_state()
        was_training = module.training
        devices = (
            [module.device.index]
            if module.device.type == "cuda"
            else []
        )
        matrices = {}
        total_loss = 0.0
        total_n = 0

        try:
            with torch.random.fork_rng(devices=devices):
                module.eval()
                with torch.no_grad():
                    for batch in self.eval_loader:
                        batch = batch.to(module.device)
                        logits = module.model_forward(batch)
                        target = batch.data["target"].argmax(dim=1)
                        pred = logits.argmax(dim=1)
                        n = target.numel()

                        total_loss += module.loss(logits, target).item() * n
                        total_n += n

                        groups = batch.data.get(
                            "stream_id", batch.data["subject_id"]
                        ).detach().cpu().reshape(n, -1)
                        target = target.detach().cpu()
                        pred = pred.detach().cpu()

                        for i in range(n):
                            group = tuple(groups[i].tolist())
                            cm = matrices.setdefault(
                                group, np.zeros((3, 3), dtype=np.int64)
                            )
                            cm[int(target[i]), int(pred[i])] += 1
        finally:
            module.train(was_training)
            random.setstate(py_state)
            np.random.set_state(np_state)

        assert total_n > 0
        total_cm = sum(matrices.values())
        stream_scores = []
        for cm in matrices.values():
            support = cm.sum(axis=1)
            present = support > 0
            stream_scores.append(
                np.mean(np.diag(cm)[present] / support[present])
            )

        row["train_eval/loss"] = total_loss / total_n
        row["train_eval/acc"] = np.trace(total_cm) / total_cm.sum()
        row["train_eval/bal_acc_stream_mean"] = float(
            np.mean(stream_scores)
        )
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(
            self.report / "curve.csv", index=False
        )

        if epoch in (33, 66, 100):
            # Full checkpoints retain optimizer and scheduler states.
            trainer.save_checkpoint(
                str(trainer.default_root_dir + f"/epoch_{epoch}.ckpt"),
                weights_only=False,
            )
            print(
                f"\nCHECKPOINT epoch={epoch} "
                f"train_eval={row['train_eval/bal_acc_stream_mean']:.4f} "
                f"val={row.get(SCORE, float('nan')):.4f}",
                flush=True,
            )

class DurationExperiment(Experiment):
    report_dir: str

    def prepare_pl_module(self, train_loader, val_loader=None):
        super().prepare_pl_module(train_loader, val_loader)
        model = self._brain_module.model
        digest = hashlib.sha256()
        for name, tensor in sorted(model.state_dict().items()):
            digest.update(name.encode())
            digest.update(
                tensor.detach().cpu().contiguous().numpy().tobytes()
            )
        rates = [
            m.p for m in model.modules()
            if isinstance(m, torch.nn.Dropout)
        ]
        assert rates and all(p == 0.25 for p in rates)
        save_json(Path(self.report_dir) / "initialization.json", {
            "seed": self.seed,
            "state_sha256": digest.hexdigest(),
            "dropout_rates": rates,
            "parameter_count": sum(p.numel() for p in model.parameters()),
        })

    def fit(self, trainer, train_loader, valid_loader):
        # Store milestone checkpoints alongside this experiment's outputs.
        trainer._default_root_dir = str(self.infra.uid_folder())
        trainer.callbacks.append(CurveAudit(train_loader, self.report_dir))
        super().fit(trainer, train_loader, valid_loader)

    def _test(self, loaders, best_model_path):
        print("Test scoring disabled.", flush=True)
        return {}

def summarize():
    rows = []
    for split in (1, 2, 3):
        for seed in SEEDS:
            folder = REPORT / f"split{split}_seed{seed}"
            if not (folder / "DONE.json").exists():
                continue
            frame = pd.read_csv(folder / "curve.csv")
            assert frame["epoch"].tolist() == list(range(1, 101))
            assert SCORE in frame and frame[SCORE].notna().all()
            for endpoint in (33, 66, 100):
                last = frame.loc[frame.epoch == endpoint].iloc[0]
                window = frame.loc[
                    frame.epoch.between(endpoint - 4, endpoint)
                ]
                prefix = frame.loc[frame.epoch <= endpoint]
                rows.append({
                    "split": split,
                    "seed": seed,
                    "epoch": endpoint,
                    "val_at_epoch": last[SCORE],
                    "val_last5_mean": window[SCORE].mean(),
                    "val_best_so_far": prefix[SCORE].max(),
                    "train_eval_last5_mean":
                        window["train_eval/bal_acc_stream_mean"].mean(),
                    "val_loss_last5_mean": window["val/loss"].mean(),
                    "train_eval_loss_last5_mean":
                        window["train_eval/loss"].mean(),
                })
    if rows:
        result = pd.DataFrame(rows)
        result.to_csv(REPORT / "summary.csv", index=False)
        print("\nCompleted-run averages:")
        print(result.groupby("epoch")[
            ["val_at_epoch", "val_last5_mean", "train_eval_last5_mean"]
        ].mean().to_string())

def main():
    assert torch.cuda.is_available(), "CUDA is unavailable."
    configs = []
    # Check all 15 source files before starting any training.
    for split in (1, 2, 3):
        for seed in SEEDS:
            path = SOURCE / (
                f"split{split}_seed{seed}_A_dropout025/resolved_config.json"
            )
            cfg = json.loads(path.read_text(encoding="utf-8"))
            assert cfg["seed"] == seed
            assert cfg["brain_model_config"]["kwargs"]["drop_prob"] == 0.25
            assert cfg["pretrained_weights_fname"] is None
            assert cfg["data"]["study"]["steps"]["split"][
                "valid_random_state"
            ] == 32 + split
            configs.append((split, seed, cfg))

    REPORT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    save_json(REPORT / "protocol.json", {
        "epochs": 100,
        "seeds": SEEDS,
        "splits": [33, 34, 35],
        "dropout": 0.25,
        "pretraining": False,
        "test_scoring": False,
        "milestones": [33, 66, 100],
        "primary": "validation score averaged over last 5 epochs at each milestone",
        "scheduler": "OneCycleLR planned for 100 epochs from the start",
        "comparison": "Within the same trajectory; not old 33-epoch runs",
        "note": "Subject splits overlap; 15 results are not independent datasets",
    })

    for index, (split, seed, source_cfg) in enumerate(configs, 1):
        name = f"split{split}_seed{seed}"
        report = REPORT / name
        report.mkdir(parents=True, exist_ok=True)
        if (report / "DONE.json").exists():
            print(f"SKIP completed: {name}", flush=True)
            continue

        cfg = copy.deepcopy(source_cfg)
        cfg.pop("audit_folder", None)
        cfg["report_dir"] = str(report)
        cfg["infra"]["folder"] = str(MODELS / name)
        cfg["infra"]["cluster"] = None
        cfg["infra"]["mode"] = "force"
        cfg["trainer_config"]["n_epochs"] = 100
        cfg["trainer_config"]["patience"] = 101
        cfg["validate_before_training"] = False
        cfg["delete_checkpoints_on_exit"] = False
        cfg["save_test_predictions"] = False
        cfg["wandb_config"] = None
        save_json(report / "resolved_config.json", cfg)

        print(f"\n===== RUN {index}/15: {name} =====", flush=True)
        experiment = DurationExperiment(**cfg)
        save_json(report / "model_location.json", {
            "folder": str(experiment.infra.uid_folder())
        })
        experiment.run()

        frame = pd.read_csv(report / "curve.csv")
        assert frame.epoch.tolist() == list(range(1, 101))
        assert SCORE in frame and frame[SCORE].notna().all()
        save_json(report / "DONE.json", {"epochs_completed": 100})
        summarize()
        del experiment
        gc.collect()
        torch.cuda.empty_cache()

    print("\nALL 15 RUNS COMPLETE")
    print(f"Results: {REPORT / 'summary.csv'}")

if __name__ == "__main__":
    main()
