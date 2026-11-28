import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

DATA_YAML = r"D:\Research_Program\Dataset_clean_grouped_v2\data_clean.yaml"
MODEL = "yolov8m.pt"

PROJECT = r"D:\Research_Program\runs\fixed22_ablation"
TEST_PROJECT = r"D:\Research_Program\runs\fixed22_ablation_test"

MAX_EPOCHS = 300
BATCH_SIZE = 16
IMAGE_SIZE = 640

DEVICE = 0
WORKERS = 0

OPTIMIZER = "AdamW"
LR0 = 0.001
LRF = 0.01
MOMENTUM = 0.937
WEIGHT_DECAY = 0.0005
WARMUP_EPOCHS = 3.0

# ------------------------------------------------------------
# ABLATION SETTINGS
# ------------------------------------------------------------

FIXED_PATIENCE = 22
MIN_DELTA = 0.0005
PROTECTION_EPOCHS = 50

ALLOWED_SEEDS = [42, 123, 2026]


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# GPU CLEANUP
# ============================================================

def clean_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# FIXED PATIENCE 22 + MIN_DELTA CALLBACK
# ============================================================

class FixedPatience22:

    def __init__(
        self,
        patience=FIXED_PATIENCE,
        min_delta=MIN_DELTA,
        protection_epochs=PROTECTION_EPOCHS,
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.protection_epochs = protection_epochs

        self.best_fitness = None
        self.best_epoch = None
        self.bad_epochs = 0

        self.stop_epoch = None

        self.history = []

    def _get_map5095(self, trainer):
        """
        Extract validation mAP@0.5:0.95 from Ultralytics trainer metrics.
        """

        metrics = getattr(trainer, "metrics", {})

        possible_keys = [
            "metrics/mAP50-95(B)",
            "metrics/mAP50-95",
            "mAP50-95",
        ]

        for key in possible_keys:
            if key in metrics:
                return float(metrics[key])

        # Fallback: search key text
        for key, value in metrics.items():
            key_lower = str(key).lower()

            if (
                "map50-95" in key_lower
                or "map_50-95" in key_lower
            ):
                return float(value)

        raise RuntimeError(
            "Could not find mAP50-95 in trainer.metrics.\n"
            f"Available metric keys: {list(metrics.keys())}"
        )

    def __call__(self, trainer):

        # trainer.epoch is zero-indexed
        epoch = int(trainer.epoch) + 1

        fitness = self._get_map5095(trainer)

        meaningful_improvement = False

        # ----------------------------------------------------
        # INITIAL BEST
        # ----------------------------------------------------

        if self.best_fitness is None:

            self.best_fitness = fitness
            self.best_epoch = epoch
            self.bad_epochs = 0

            meaningful_improvement = True

        # ----------------------------------------------------
        # MEANINGFUL IMPROVEMENT
        # ----------------------------------------------------

        elif fitness > self.best_fitness + self.min_delta:

            self.best_fitness = fitness
            self.best_epoch = epoch
            self.bad_epochs = 0

            meaningful_improvement = True

        # ----------------------------------------------------
        # NO MEANINGFUL IMPROVEMENT
        # ----------------------------------------------------

        else:

            # Do not allow stopping during protection period
            if epoch > self.protection_epochs:
                self.bad_epochs += 1

        # ----------------------------------------------------
        # LOG
        # ----------------------------------------------------

        record = {
            "epoch": epoch,
            "fitness_map5095": fitness,
            "best_meaningful_fitness": self.best_fitness,
            "best_meaningful_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "patience": self.patience,
            "meaningful_improvement": meaningful_improvement,
        }

        self.history.append(record)

        print(
            f"[FIXED-22] "
            f"Epoch={epoch:3d} | "
            f"mAP50-95={fitness:.6f} | "
            f"Best={self.best_fitness:.6f} | "
            f"BestEpoch={self.best_epoch} | "
            f"BadEpochs={self.bad_epochs}/{self.patience}"
        )

        # ----------------------------------------------------
        # STOP CONDITION
        # ----------------------------------------------------

        if (
            epoch > self.protection_epochs
            and self.bad_epochs >= self.patience
        ):

            self.stop_epoch = epoch

            print("\n" + "=" * 72)
            print("FIXED-PATIENCE-22 EARLY STOPPING TRIGGERED")
            print("=" * 72)
            print(f"Stop epoch:              {epoch}")
            print(f"Best meaningful epoch:   {self.best_epoch}")
            print(
                f"Best meaningful mAP50-95:{self.best_fitness:.6f}"
            )
            print(f"Fixed patience:          {self.patience}")
            print(f"Minimum delta:           {self.min_delta}")
            print("=" * 72 + "\n")

            trainer.stop = True


# ============================================================
# HELD-OUT TEST EVALUATION
# ============================================================

def evaluate_test(
    best_weights,
    seed,
):
    print("\n" + "=" * 72)
    print("HELD-OUT TEST EVALUATION")
    print("=" * 72)

    model = YOLO(str(best_weights))

    metrics = model.val(
        data=DATA_YAML,
        split="test",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=WORKERS,
        plots=True,
        project=TEST_PROJECT,
        name=f"fixed22_seed{seed}",
        exist_ok=False,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)

    helmet_ap50 = None
    no_helmet_ap50 = None

    try:
        ap50_values = [
            float(x)
            for x in metrics.box.ap50.tolist()
        ]

        names = getattr(metrics, "names", None)

        if names is None:
            names = model.names

        for class_id, ap50 in enumerate(ap50_values):

            class_name = (
                str(names[class_id])
                .strip()
                .lower()
                .replace("-", "_")
                .replace(" ", "_")
            )

            if class_name in {
                "helmet",
                "with_helmet",
            }:
                helmet_ap50 = ap50

            elif class_name in {
                "no_helmet",
                "nohelmet",
                "without_helmet",
            }:
                no_helmet_ap50 = ap50

    except Exception:
        pass

    results = {
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map5095": map5095,
        "helmet_ap50": helmet_ap50,
        "no_helmet_ap50": no_helmet_ap50,
    }

    print(f"Precision:       {precision:.6f}")
    print(f"Recall:          {recall:.6f}")
    print(f"mAP@0.5:         {map50:.6f}")
    print(f"mAP@0.5:0.95:    {map5095:.6f}")

    if helmet_ap50 is not None:
        print(f"Helmet AP@0.5:   {helmet_ap50:.6f}")

    if no_helmet_ap50 is not None:
        print(f"No-Helmet AP@0.5:{no_helmet_ap50:.6f}")

    del model
    clean_gpu_memory()

    return results


# ============================================================
# TRAINING
# ============================================================

def run(seed):

    if seed not in ALLOWED_SEEDS:
        raise ValueError(
            f"Seed must be one of {ALLOWED_SEEDS}"
        )

    set_seed(seed)
    clean_gpu_memory()

    run_name = f"yolov8m_fixed22_clean_seed{seed}"

    run_dir = Path(PROJECT) / run_name

    if run_dir.exists():
        raise FileExistsError(
            f"\nRun directory already exists:\n"
            f"{run_dir}\n\n"
            "Do not overwrite a completed experiment."
        )

    print("\n" + "=" * 80)
    print("YOLOv8m FIXED-PATIENCE-22 ABLATION")
    print("=" * 80)
    print(f"Seed:              {seed}")
    print(f"Dataset:           {DATA_YAML}")
    print(f"Model:             {MODEL}")
    print(f"Maximum epochs:    {MAX_EPOCHS}")
    print(f"Fixed patience:    {FIXED_PATIENCE}")
    print(f"Minimum delta:     {MIN_DELTA}")
    print(f"Protection epochs: {PROTECTION_EPOCHS}")
    print("=" * 80 + "\n")

    model = YOLO(MODEL)

    callback = FixedPatience22()

    model.add_callback(
        "on_fit_epoch_end",
        callback,
    )

    start_time = time.time()

    model.train(
        data=DATA_YAML,

        epochs=MAX_EPOCHS,

        # IMPORTANT:
        # disable Ultralytics built-in early stopping.
        patience=0,

        batch=BATCH_SIZE,
        imgsz=IMAGE_SIZE,

        device=DEVICE,
        workers=WORKERS,

        optimizer=OPTIMIZER,

        lr0=LR0,
        lrf=LRF,

        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,

        warmup_epochs=WARMUP_EPOCHS,

        cos_lr=False,

        box=7.5,
        cls=0.5,
        dfl=1.5,

        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,

        translate=0.1,
        scale=0.5,

        fliplr=0.5,

        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,

        close_mosaic=10,

        amp=True,

        seed=seed,
        deterministic=True,

        project=PROJECT,
        name=run_name,

        plots=True,
        exist_ok=False,
    )

    elapsed_hours = (
        time.time() - start_time
    ) / 3600.0

    # --------------------------------------------------------
    # DETERMINE ACTUAL STOP EPOCH
    # --------------------------------------------------------

    if callback.stop_epoch is not None:
        stop_epoch = callback.stop_epoch
    else:
        stop_epoch = len(callback.history)

    # --------------------------------------------------------
    # SAVE CALLBACK LOG
    # --------------------------------------------------------

    import csv

    log_path = run_dir / "fixed22_log.csv"

    with open(
        log_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "fitness_map5095",
                "best_meaningful_fitness",
                "best_meaningful_epoch",
                "bad_epochs",
                "patience",
                "meaningful_improvement",
            ],
        )

        writer.writeheader()
        writer.writerows(callback.history)

    # --------------------------------------------------------
    # TEST BEST WEIGHTS
    # --------------------------------------------------------

    best_weights = (
        run_dir
        / "weights"
        / "best.pt"
    )

    if not best_weights.exists():
        raise FileNotFoundError(
            f"best.pt not found:\n{best_weights}"
        )

    test_results = evaluate_test(
        best_weights=best_weights,
        seed=seed,
    )

    # --------------------------------------------------------
    # METADATA
    # --------------------------------------------------------

    metadata = {
        "method": "Fixed_ES_Delta_P22",
        "seed": seed,
        "data": DATA_YAML,
        "model": MODEL,

        "max_epochs": MAX_EPOCHS,

        "fixed_patience": FIXED_PATIENCE,
        "min_delta": MIN_DELTA,
        "stopping_protection_epochs": PROTECTION_EPOCHS,

        "meaningful_best_epoch":
            callback.best_epoch,

        "best_meaningful_fitness":
            callback.best_fitness,

        "stop_epoch": stop_epoch,

        "epochs_completed": stop_epoch,

        "training_time_hours":
            elapsed_hours,

        "clean_test":
            test_results,
    }

    metadata_path = (
        run_dir
        / "research_experiment_metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("FIXED-PATIENCE-22 EXPERIMENT FINISHED")
    print("=" * 80)
    print(f"Seed:                    {seed}")
    print(
        f"Best meaningful epoch:   "
        f"{callback.best_epoch}"
    )
    print(
        f"Stop epoch:              "
        f"{stop_epoch}"
    )
    print(
        f"Training time:           "
        f"{elapsed_hours:.2f} h"
    )
    print(
        f"Epochs avoided:          "
        f"{MAX_EPOCHS - stop_epoch}"
    )
    print(
        f"Budget reduction:        "
        f"{100 * (MAX_EPOCHS-stop_epoch)/MAX_EPOCHS:.2f}%"
    )
    print("=" * 80)


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description=(
            "YOLOv8m fixed-patience-22 "
            "delta-aware ablation."
        )
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=ALLOWED_SEEDS,
    )

    return parser.parse_args()


if __name__ == "__main__":

    args = parse_args()

    run(args.seed)