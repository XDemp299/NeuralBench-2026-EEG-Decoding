import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

import online_ea_train as experiment_code

ROOT = Path("/mnt/c/neuroai-track2")
REPORT = ROOT / "online-ea-raw-control-v1"
MODELS = Path.home() / "neuroai-track2/online-ea-raw-control-v1"

# 确认复用的是已经修复加载设置的训练脚本。
source = inspect.getsource(experiment_code.main)
assert 'cfg["data"]["num_workers"] = 0' in source
assert 'cfg["data"]["persistent_workers"] = False' in source

OriginalAlignedCollate = experiment_code.AlignedCollate


class RawVerifiedCollate(OriginalAlignedCollate):
    """沿用窗口身份检查，但返回未经EA替换的原始输入。"""

    def __call__(self, samples):
        batch = self.original_collate(samples)
        indices = np.array([
            self.lookup[experiment_code.segment_key(s)]
            for s in batch.segments
        ], dtype=np.int64)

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

        # 关键：保留原来的neuro，不去均值、不做空间对齐。
        assert batch.data["neuro"].shape[1:] == (41, 480)
        return batch


def main():
    REPORT.mkdir(parents=True, exist_ok=True)

    # 复用同一训练、初始化检查、checkpoint和评分实现。
    # 只更换输入处理，并写入独立目录。
    experiment_code.AlignedCollate = RawVerifiedCollate
    experiment_code.REPORT = REPORT
    experiment_code.MODELS = MODELS

    print(
        "\nRAW CONTROL: original EEG input, num_workers=0, "
        "no online alignment.\n"
        "The reused trainer may print 'onlineEA'; "
        "in this run that label refers to the RAW CONTROL.\n",
        flush=True,
    )
    experiment_code.main()

    comparisons = []
    for split in (1, 2, 3):
        name = f"split{split}_seed33"
        control_dir = REPORT / name
        ea_dir = ROOT / "online-ea-training-v1" / name

        control = json.loads(
            (control_dir / "official_score.json").read_text()
        )
        ea = json.loads(
            (ea_dir / "official_score.json").read_text()
        )

        control_cfg = json.loads(
            (control_dir / "resolved_config.json").read_text()
        )
        ea_cfg = json.loads(
            (ea_dir / "resolved_config.json").read_text()
        )

        # 验证两边训练配置一致，排除输出路径等非训练字段。
        for cfg in (control_cfg, ea_cfg):
            cfg.pop("infra", None)
            cfg.pop("report_dir", None)
        assert control_cfg == ea_cfg, (
            f"split{split}: training configurations differ."
        )

        control_init = json.loads(
            (control_dir / "initialization.json").read_text()
        )
        ea_init = json.loads(
            (ea_dir / "initialization.json").read_text()
        )
        assert (
            control_init["state_sha256"]
            == ea_init["state_sha256"]
        )

        # 复用脚本的字段名；这里读取的是原始输入对照的成绩。
        raw_score = control["online_ea_single_model"]
        ea_score = ea["online_ea_single_model"]
        historical_score = control["baseline_single_model"]

        comparisons.append({
            "split": split,
            "seed": 33,
            "historical_raw": historical_score,
            "matched_raw_control": raw_score,
            "online_ea": ea_score,
            "loader_change_pp":
                100 * (raw_score - historical_score),
            "ea_vs_matched_control_pp":
                100 * (ea_score - raw_score),
        })

    frame = pd.DataFrame(comparisons)
    frame.to_csv(
        REPORT / "matched_comparison.csv", index=False
    )

    (REPORT / "control_description.json").write_text(
        json.dumps({
            "input": "Original EEG; no EA and no extra centering",
            "num_workers": 0,
            "persistent_workers": False,
            "splits": [1, 2, 3],
            "seed": 33,
            "epochs": 100,
            "initial_weights_match_ea": True,
            "training_configs_match_ea": True,
            "test_scoring": False,
            "note":
                "online_ea_single_model in the reused score files "
                "means the RAW control score in this directory.",
        }, indent=2),
        encoding="utf-8",
    )

    print("\nMATCHED COMPARISON:")
    print(frame.to_string(index=False))
    print("\nMEAN CHANGES:")
    print(frame[[
        "loader_change_pp",
        "ea_vs_matched_control_pp",
    ]].mean().to_string())
    print("\nONLINE EA MATCHED CONTROL COMPLETE")
    print(REPORT / "matched_comparison.csv")


if __name__ == "__main__":
    main()
