# Minimum-delta sensitivity analysis

Supporting materials for Section 6.2 and Table 9 of the manuscript *Delta-Aware Adaptive Early Stopping for Efficient YOLOv8m-Based Motorcycle Helmet Detection*.

The script was reconstructed from the documented stopping rule and original training logs; it is not represented as the original analysis source file. Input CSVs are copies of the original SES results and AES callback logs, organized by seed (42, 123, 2026). The original SES runs ended at epochs 148, 230 and 223, respectively.

## Run

From this directory using Python 3:

```powershell
python delta_sensitivity.py
```

To also regenerate the plot, install matplotlib and run:

```powershell
python -m pip install matplotlib
python delta_sensitivity.py --plot
```

The script writes `delta_sensitivity_results.csv` and, with `--plot`, `delta_sensitivity_reproduced.png` and `.svg`. The reproduced plot may differ visually from the manuscript figure. `original_figures/` contains the previously generated sensitivity figures.

## Method

The replay monitors the recorded validation mAP50–95 (which agrees with the AES callback fitness to the available precision). The meaningful best is initialized to negative infinity and updated only if current fitness strictly exceeds the previous meaningful best plus delta. Patience is 30 through epoch 50 and then decreases according to `max(12, round(30 - (epoch - 50)/250*18))`. A stop is permitted at epoch 50 or later if the elapsed epochs since the meaningful best reach the active patience. Maximum budget is 300 epochs. The script rejects censored replays if the stopping condition is not reached in the recorded trajectory and checks the original AES stopping points at delta 0.0005. Standard deviations are sample standard deviations; reductions use the mean actual SES stopping epoch.

## Limitations

This is offline replay of the original, pre-screening validation trajectories, not retraining. The original experimental partitions exhibited shared-source image leakage. Results describe preliminary stopping behavior; they do not establish alternative-threshold detection accuracy, actual wall-clock savings, or generalization on the screened dataset.
