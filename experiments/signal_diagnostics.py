from pathlib import Path
import pandas as pd

source = Path("C:/neuroai-track2")
output = Path(__file__).resolve().parents[1] / "results"

predictions = pd.concat([
    pd.read_csv(f)
    for f in (source / "error-association-v1").glob("split*_seed*.csv")
], ignore_index=True)

windows = pd.concat([
    pd.read_csv(f)
    for f in (source / "signal-audit-v1").glob("*_windows.csv")
], ignore_index=True)

summary = predictions.groupby(["split", "correct"]).agg(
    predictions=("correct", "size"),
    median_rms=("frontal_rms_uV", "median"),
    median_peak_to_peak=("frontal_peak_to_peak_uV", "median"),
    median_delta_fraction=("frontal_delta_fraction", "median"),
    median_confidence=("confidence", "median")
).reset_index()

quality = windows.groupby(["split", "subset"]).agg(
    windows=("window_index", "size"),
    max_flat_channels=("exact_flat_channels", "max"),
    max_low_amplitude_channels=("very_low_amplitude_channels", "max")
).reset_index()

summary.to_csv(output / "signal_error_analysis.csv", index=False)
quality.to_csv(output / "signal_quality_summary.csv", index=False)

print(summary)
print(quality)
print("Signal diagnostics completed.")
