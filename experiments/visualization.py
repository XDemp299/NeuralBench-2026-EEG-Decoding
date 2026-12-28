from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
output = root / "figures"
output.mkdir(exist_ok=True)

df = pd.read_csv(root / "results/sincshallow_comparison.csv")

fig, ax = plt.subplots(figsize=(10, 5.5))

for lr, color in [(0.0003, "#2563EB"), (0.001, "#059669")]:
    data = df[df.learning_rate == lr]
    ax.plot(
        range(6),
        data.official_validation * 100,
        marker="o",
        linewidth=2.5,
        color=color,
        label=f"SincShallowNet (LR={lr})"
    )

baseline = df[df.learning_rate == 0.0003]

ax.plot(
    range(6),
    baseline.eegnet_same_seed * 100,
    marker="s",
    linestyle="--",
    linewidth=2,
    color="#64748B",
    label="EEGNet Baseline"
)

ax.set_xticks(range(6))
ax.set_xticklabels([
    f"Split {s}\nSeed {n}"
    for s, n in zip(baseline.split, baseline.seed)
])

ax.set_ylabel("Validation Score (%)")
ax.set_title(
    "SincShallowNet vs. EEGNet",
    fontsize=17,
    fontweight="bold",
    pad=18
)

ax.grid(axis="y", alpha=0.25)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, ncol=3, fontsize=9)
ax.set_ylim(35, 70)

plt.tight_layout()
plt.savefig(output / "sinc_comparison.png", dpi=300)
plt.close()

print("Figure generated successfully.")