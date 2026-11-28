
from __future__ import annotations

import os

# Keep the same Windows/CUDA stability choice for every method.
os.environ["PIN_MEMORY"] = "False"

import argparse
import csv
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from ultralytics import YOLO


# ============================================================
# FINAL DATASET / OUTPUTS
# ============================================================

DEFAULT_DATA = (
    r"D:\Research_Program\Dataset_clean_grouped_v2\data_clean.yaml"
)

DEFAULT_MODEL = "yolov8m.pt"

# Keep final clean-split experiments separate from old runs.
DEFAULT_PROJECT = r"D:\Research_Program\runs\clean_final"

DEFAULT_TEST_PROJECT = (
    r"D:\Research_Program\runs\clean_final_test"
)


# ============================================================
# FIXED TRAINING SETTINGS
# ============================================================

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
OPTIMIZER_WARMUP_EPOCHS = 3.0

COS_LR = False

MOSAIC = 1.0
MIXUP = 0.0
COPY_PASTE = 0.0
CLOSE_MOSAIC = 10

AMP = True
DETERMINISTIC = True

ALLOWED_SEEDS = (42, 123, 2026)


# ============================================================
# STOPPING SETTINGS
# ============================================================

# SES
STANDARD_PATIENCE = 30

# Fixed-ES-Delta
FIXED_PATIENCE = 30
FIXED_MIN_DELTA = 0.0005

# The same protection period is used in Fixed-ES-Delta and AES
# so that their main difference is fixed vs adaptive patience.
STOPPING_PROTECTION_EPOCHS = 50

# AES
ADAPTIVE_INITIAL_PATIENCE = 30
ADAPTIVE_MIN_PATIENCE = 12
ADAPTIVE_MIN_DELTA = 0.0005


# ============================================================
# GENERAL HELPERS
# ============================================================

def to_float(value: Any) -> float | None:
    if value is None:
        return None

    try:
        result = float(value)
    except (TypeError, ValueError):
        try:
            result = float(value.item())
        except (AttributeError, TypeError, ValueError):
            return None

    if not math.isfinite(result):
        return None

    return result


def clean_gpu_memory() -> None:
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def ensure_summary_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.exists():
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "method",
            "seed",
            "epochs_completed",
            "stop_epoch",
            "meaningful_best_epoch",
            "best_meaningful_fitness",
            "training_time_hours",
            "test_precision",
            "test_recall",
            "test_mAP50",
            "test_mAP50_95",
            "helmet_AP50",
            "no_helmet_AP50",
            "run_dir",
            "best_weights",
        ])


def common_training_arguments(
    data: str,
    seed: int,
    project: str,
    name: str,
) -> dict:
    return {
        "data": data,
        "epochs": MAX_EPOCHS,

        "batch": BATCH_SIZE,
        "imgsz": IMAGE_SIZE,
        "device": DEVICE,
        "workers": WORKERS,

        "optimizer": OPTIMIZER,
        "lr0": LR0,
        "lrf": LRF,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "warmup_epochs": OPTIMIZER_WARMUP_EPOCHS,

        "cos_lr": COS_LR,

        "mosaic": MOSAIC,
        "mixup": MIXUP,
        "copy_paste": COPY_PASTE,
        "close_mosaic": CLOSE_MOSAIC,

        "seed": seed,
        "deterministic": DETERMINISTIC,
        "amp": AMP,

        "val": True,
        "save": True,
        "plots": True,

        "project": project,
        "name": name,

        # Never overwrite an old completed run accidentally.
        "exist_ok": False,
    }


def get_epochs_completed(model: YOLO) -> int:
    trainer = getattr(model, "trainer", None)

    if trainer is None:
        return 0

    epoch = getattr(trainer, "epoch", None)

    if epoch is None:
        return 0

    return int(epoch) + 1


# ============================================================
# FIXED-ES-DELTA CALLBACK
# ============================================================

class FixedESDelta:
    """
    Fixed patience with a minimum meaningful-improvement threshold.

    Meaningful improvement:
        fitness > best_fitness + 0.0005

    Stop:
        epoch - best_epoch >= 30

    Stopping is protected during the first 50 epochs, matching AES.
    """

    def __init__(
        self,
        patience: int = FIXED_PATIENCE,
        min_delta: float = FIXED_MIN_DELTA,
        protection_epochs: int = STOPPING_PROTECTION_EPOCHS,
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.protection_epochs = protection_epochs

        self.best_fitness = -math.inf
        self.best_epoch = 0
        self.last_epoch = 0
        self.stop_epoch: int | None = None

        self.last_processed_epoch = -1
        self.log_path: Path | None = None

    def initialize_log(self, trainer: Any) -> None:
        if self.log_path is not None:
            return

        self.log_path = (
            Path(trainer.save_dir)
            / "fixed_es_delta_log.csv"
        )

        with self.log_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "fitness",
                "best_meaningful_fitness",
                "best_meaningful_epoch",
                "fixed_patience",
                "epochs_since_best",
                "min_delta",
                "protection_epochs",
                "meaningful_improvement",
                "early_stop_triggered",
            ])

    def __call__(self, trainer: Any) -> None:
        epoch = int(trainer.epoch) + 1

        if epoch == self.last_processed_epoch:
            return

        fitness = to_float(
            getattr(trainer, "fitness", None)
        )

        if fitness is None:
            return

        self.last_processed_epoch = epoch
        self.last_epoch = epoch

        if self.best_epoch == 0:
            meaningful_improvement = True
        else:
            meaningful_improvement = (
                fitness
                >
                self.best_fitness
                + self.min_delta
            )

        if meaningful_improvement:
            self.best_fitness = fitness
            self.best_epoch = epoch

        epochs_since_best = (
            epoch - self.best_epoch
        )

        stop_requested = (
            epoch >= self.protection_epochs
            and
            epochs_since_best >= self.patience
        )

        self.initialize_log(trainer)

        assert self.log_path is not None

        with self.log_path.open(
            "a",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{fitness:.8f}",
                f"{self.best_fitness:.8f}",
                self.best_epoch,
                self.patience,
                epochs_since_best,
                self.min_delta,
                self.protection_epochs,
                meaningful_improvement,
                stop_requested,
            ])

        print(
            f"\n[Fixed-ES-Delta] "
            f"Epoch={epoch} | "
            f"Fitness={fitness:.6f} | "
            f"Best={self.best_fitness:.6f} | "
            f"BestEpoch={self.best_epoch} | "
            f"SinceBest={epochs_since_best} | "
            f"Patience={self.patience} | "
            f"Delta={self.min_delta}"
        )

        if stop_requested:
            self.stop_epoch = epoch

            print("\n" + "=" * 72)
            print("FIXED-ES-DELTA EARLY STOPPING TRIGGERED")
            print("=" * 72)
            print(f"Stopping epoch:            {epoch}")
            print(f"Meaningful best epoch:     {self.best_epoch}")
            print(f"Best meaningful fitness:   {self.best_fitness:.6f}")
            print(f"Epochs since best:         {epochs_since_best}")
            print(f"Fixed patience:            {self.patience}")
            print(f"Minimum delta:             {self.min_delta}")
            print("=" * 72 + "\n")

            trainer.stop = True


# ============================================================
# AES CALLBACK
# ============================================================

class AdaptiveEarlyStopping:
    """
    Original AES rule used in the paper.

    1. First 50 epochs are protected from early stopping.
    2. A meaningful improvement requires:
           fitness > best_fitness + 0.0005
    3. Patience decreases linearly from 30 to 12.
    4. Stop when epochs since meaningful best >= current patience.
    """

    def __init__(
        self,
        protection_epochs: int = STOPPING_PROTECTION_EPOCHS,
        initial_patience: int = ADAPTIVE_INITIAL_PATIENCE,
        minimum_patience: int = ADAPTIVE_MIN_PATIENCE,
        min_delta: float = ADAPTIVE_MIN_DELTA,
    ) -> None:
        self.protection_epochs = protection_epochs
        self.initial_patience = initial_patience
        self.minimum_patience = minimum_patience
        self.min_delta = min_delta

        self.best_fitness = -math.inf
        self.best_epoch = 0
        self.last_epoch = 0
        self.stop_epoch: int | None = None

        self.last_processed_epoch = -1
        self.log_path: Path | None = None

    def calculate_patience(
        self,
        epoch: int,
        total_epochs: int,
    ) -> int:
        # Preserve the original AES formula.
        if epoch <= self.protection_epochs:
            return self.initial_patience

        denominator = (
            total_epochs - self.protection_epochs
        )

        if denominator <= 0:
            return self.minimum_patience

        progress = (
            epoch - self.protection_epochs
        ) / denominator

        progress = max(
            0.0,
            min(1.0, progress),
        )

        difference = (
            self.initial_patience
            - self.minimum_patience
        )

        patience = round(
            self.initial_patience
            - progress * difference
        )

        return max(
            self.minimum_patience,
            patience,
        )

    def initialize_log(self, trainer: Any) -> None:
        if self.log_path is not None:
            return

        self.log_path = (
            Path(trainer.save_dir)
            / "adaptive_es_log.csv"
        )

        with self.log_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "fitness",
                "mAP50",
                "mAP50_95",
                "best_fitness",
                "best_epoch",
                "adaptive_patience",
                "epochs_without_improvement",
                "meaningful_improvement",
                "stop_requested",
            ])

    def __call__(self, trainer: Any) -> None:
        epoch = int(trainer.epoch) + 1

        if epoch == self.last_processed_epoch:
            return

        fitness = to_float(
            getattr(trainer, "fitness", None)
        )

        if fitness is None:
            return

        self.last_processed_epoch = epoch
        self.last_epoch = epoch

        metrics = (
            getattr(trainer, "metrics", {})
            or {}
        )

        map50 = to_float(
            metrics.get("metrics/mAP50(B)")
        )

        map5095 = to_float(
            metrics.get("metrics/mAP50-95(B)")
        )

        total_epochs = int(
            getattr(
                trainer,
                "epochs",
                trainer.args.epochs,
            )
        )

        current_patience = (
            self.calculate_patience(
                epoch,
                total_epochs,
            )
        )

        if self.best_epoch == 0:
            meaningful_improvement = True
        else:
            meaningful_improvement = (
                fitness
                >
                self.best_fitness
                + self.min_delta
            )

        if meaningful_improvement:
            self.best_fitness = fitness
            self.best_epoch = epoch

        epochs_without_improvement = (
            epoch - self.best_epoch
        )

        stop_requested = (
            epoch >= self.protection_epochs
            and
            epochs_without_improvement
            >= current_patience
        )

        self.initialize_log(trainer)

        assert self.log_path is not None

        with self.log_path.open(
            "a",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{fitness:.8f}",
                (
                    f"{map50:.8f}"
                    if map50 is not None
                    else ""
                ),
                (
                    f"{map5095:.8f}"
                    if map5095 is not None
                    else ""
                ),
                f"{self.best_fitness:.8f}",
                self.best_epoch,
                current_patience,
                epochs_without_improvement,
                meaningful_improvement,
                stop_requested,
            ])

        print(
            f"\n[AES] "
            f"Epoch={epoch}/{total_epochs} | "
            f"Fitness={fitness:.6f} | "
            f"Best={self.best_fitness:.6f} | "
            f"BestEpoch={self.best_epoch} | "
            f"SinceBest={epochs_without_improvement} | "
            f"Patience={current_patience} | "
            f"Delta={self.min_delta}"
        )

        if stop_requested:
            self.stop_epoch = epoch

            print("\n" + "=" * 72)
            print("ADAPTIVE EARLY STOPPING TRIGGERED")
            print("=" * 72)
            print(f"Stopping epoch:            {epoch}")
            print(f"Meaningful best epoch:     {self.best_epoch}")
            print(f"Best meaningful fitness:   {self.best_fitness:.6f}")
            print(f"Epochs since best:         {epochs_without_improvement}")
            print(f"Current adaptive patience: {current_patience}")
            print(f"Minimum delta:             {self.min_delta}")
            print("=" * 72 + "\n")

            trainer.stop = True


# ============================================================
# HELD-OUT TEST EVALUATION
# ============================================================

def evaluate_best_checkpoint(
    best_weights: Path,
    data: str,
    method: str,
    seed: int,
    test_project: str,
) -> dict:
    if not best_weights.is_file():
        raise FileNotFoundError(
            f"best.pt was not found:\n{best_weights}"
        )

    print("\n" + "=" * 72)
    print("HELD-OUT CLEAN TEST EVALUATION")
    print("=" * 72)
    print(f"Method: {method}")
    print(f"Seed:   {seed}")
    print(f"Model:  {best_weights}")
    print("=" * 72 + "\n")

    test_model = YOLO(str(best_weights))

    metrics = test_model.val(
        data=data,
        split="test",
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=WORKERS,
        plots=True,
        project=test_project,
        name=f"{method}_seed{seed}",
        exist_ok=False,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)

    # Per-class AP@0.5, if exposed by this Ultralytics version.
    helmet_ap50 = None
    no_helmet_ap50 = None

    try:
        ap50_values = [
            float(x)
            for x in metrics.box.ap50.tolist()
        ]

        names = getattr(metrics, "names", None)

        if names is None:
            names = test_model.names

        for class_id, ap50 in enumerate(ap50_values):
            class_name = str(names[class_id]).strip().lower()
            normalized = (
                class_name
                .replace("-", "_")
                .replace(" ", "_")
            )

            if normalized in {
                "helmet",
                "with_helmet",
            }:
                helmet_ap50 = ap50

            elif normalized in {
                "no_helmet",
                "nohelmet",
                "without_helmet",
            }:
                no_helmet_ap50 = ap50

    except Exception:
        # Overall metrics are still valid even if a particular
        # Ultralytics build exposes per-class AP differently.
        pass

    print("\nCLEAN TEST RESULTS")
    print(f"Precision:       {precision:.6f}")
    print(f"Recall:          {recall:.6f}")
    print(f"mAP@0.5:         {map50:.6f}")
    print(f"mAP@0.5:0.95:    {map5095:.6f}")

    if helmet_ap50 is not None:
        print(f"Helmet AP@0.5:   {helmet_ap50:.6f}")

    if no_helmet_ap50 is not None:
        print(f"No_Helmet AP@0.5:{no_helmet_ap50:.6f}")

    del test_model
    clean_gpu_memory()

    return {
        "precision": precision,
        "recall": recall,
        "map50": map50,
        "map5095": map5095,
        "helmet_ap50": helmet_ap50,
        "no_helmet_ap50": no_helmet_ap50,
    }


# ============================================================
# SINGLE EXPERIMENT
# ============================================================

def run_experiment(
    method: str,
    seed: int,
    data: str,
    project: str,
    test_project: str,
) -> None:
    clean_gpu_memory()

    method_names = {
        "standard": "SES",
        "fixed": "Fixed_ES_Delta",
        "adaptive": "AES",
    }

    short_method = method_names[method]

    run_name = (
        f"helmet_yolov8m"
        f"{short_method.lower()}_"
        f"clean_seed{seed}"
    )

    run_dir = Path(project) / run_name

    if run_dir.exists():
        raise FileExistsError(
            "\nRun directory already exists:\n"
            f"{run_dir}\n\n"
            "Do not overwrite a completed experiment. "
            "If it is an incomplete failed run, delete only "
            "that specific folder before restarting."
        )

    print("\n" + "=" * 80)
    print("FINAL CLEAN-SPLIT EXPERIMENT")
    print("=" * 80)
    print(f"Method:             {short_method}")
    print(f"Seed:               {seed}")
    print(f"Dataset:            {data}")
    print(f"Model:              {DEFAULT_MODEL}")
    print(f"Maximum epochs:     {MAX_EPOCHS}")
    print(f"Image size:         {IMAGE_SIZE}")
    print(f"Batch size:         {BATCH_SIZE}")
    print(f"Optimizer:          {OPTIMIZER}")
    print(f"lr0:                {LR0}")
    print(f"lrf:                {LRF}")
    print(f"Weight decay:       {WEIGHT_DECAY}")
    print(f"Optimizer warmup:   {OPTIMIZER_WARMUP_EPOCHS}")
    print(f"Seed:               {seed}")
    print(f"Deterministic:      {DETERMINISTIC}")
    print("=" * 80 + "\n")

    model = YOLO(DEFAULT_MODEL)

    callback = None

    args = common_training_arguments(
        data=data,
        seed=seed,
        project=project,
        name=run_name,
    )

    if method == "standard":
        # Ultralytics built-in fixed early stopping.
        args["patience"] = STANDARD_PATIENCE

        print(
            f"SES built-in patience: "
            f"{STANDARD_PATIENCE}"
        )

    elif method == "fixed":
        callback = FixedESDelta()

        model.add_callback(
            "on_fit_epoch_end",
            callback,
        )

        # Disable built-in ES; the custom callback controls stopping.
        args["patience"] = 0

        print(
            f"Fixed patience:       {FIXED_PATIENCE}"
        )
        print(
            f"Minimum delta:        {FIXED_MIN_DELTA}"
        )
        print(
            f"Stopping protection:  "
            f"{STOPPING_PROTECTION_EPOCHS} epochs"
        )

    elif method == "adaptive":
        callback = AdaptiveEarlyStopping()

        model.add_callback(
            "on_fit_epoch_end",
            callback,
        )

        # Disable built-in ES; AES controls stopping.
        args["patience"] = 0

        print(
            f"Initial patience:     "
            f"{ADAPTIVE_INITIAL_PATIENCE}"
        )
        print(
            f"Minimum patience:     "
            f"{ADAPTIVE_MIN_PATIENCE}"
        )
        print(
            f"Minimum delta:        "
            f"{ADAPTIVE_MIN_DELTA}"
        )
        print(
            f"Stopping protection:  "
            f"{STOPPING_PROTECTION_EPOCHS} epochs"
        )

    start_time = time.perf_counter()

    model.train(**args)

    training_seconds = (
        time.perf_counter() - start_time
    )

    training_time_hours = (
        training_seconds / 3600.0
    )

    epochs_completed = get_epochs_completed(model)

    meaningful_best_epoch = None
    best_meaningful_fitness = None
    stop_epoch = epochs_completed

    if callback is not None:
        meaningful_best_epoch = callback.best_epoch
        best_meaningful_fitness = callback.best_fitness

        if callback.stop_epoch is not None:
            stop_epoch = callback.stop_epoch

    best_weights = (
        run_dir
        / "weights"
        / "best.pt"
    )

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Method:               {short_method}")
    print(f"Seed:                 {seed}")
    print(f"Epochs completed:     {epochs_completed}")
    print(f"Stop epoch:           {stop_epoch}")

    if meaningful_best_epoch is not None:
        print(
            f"Meaningful best epoch:{meaningful_best_epoch}"
        )
        print(
            f"Best meaningful fit.: "
            f"{best_meaningful_fitness:.8f}"
        )

    print(
        f"Training time:        "
        f"{training_time_hours:.3f} h"
    )
    print("=" * 80 + "\n")

    # Save experiment metadata before test evaluation.
    metadata = {
        "method": short_method,
        "seed": seed,
        "data": data,
        "model": DEFAULT_MODEL,
        "max_epochs": MAX_EPOCHS,
        "batch": BATCH_SIZE,
        "imgsz": IMAGE_SIZE,
        "device": DEVICE,
        "workers": WORKERS,
        "optimizer": OPTIMIZER,
        "lr0": LR0,
        "lrf": LRF,
        "momentum": MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "optimizer_warmup_epochs": OPTIMIZER_WARMUP_EPOCHS,
        "cos_lr": COS_LR,
        "mosaic": MOSAIC,
        "mixup": MIXUP,
        "copy_paste": COPY_PASTE,
        "close_mosaic": CLOSE_MOSAIC,
        "amp": AMP,
        "deterministic": DETERMINISTIC,
        "standard_patience": (
            STANDARD_PATIENCE
            if method == "standard"
            else None
        ),
        "fixed_patience": (
            FIXED_PATIENCE
            if method == "fixed"
            else None
        ),
        "adaptive_initial_patience": (
            ADAPTIVE_INITIAL_PATIENCE
            if method == "adaptive"
            else None
        ),
        "adaptive_min_patience": (
            ADAPTIVE_MIN_PATIENCE
            if method == "adaptive"
            else None
        ),
        "min_delta": (
            None
            if method == "standard"
            else (
                FIXED_MIN_DELTA
                if method == "fixed"
                else ADAPTIVE_MIN_DELTA
            )
        ),
        "stopping_protection_epochs": (
            None
            if method == "standard"
            else STOPPING_PROTECTION_EPOCHS
        ),
        "epochs_completed": epochs_completed,
        "stop_epoch": stop_epoch,
        "meaningful_best_epoch": meaningful_best_epoch,
        "best_meaningful_fitness": (
            None
            if best_meaningful_fitness is None
            else float(best_meaningful_fitness)
        ),
        "training_time_hours": training_time_hours,
    }

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        run_dir
        / "research_experiment_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    # Release training model before test evaluation.
    del model
    clean_gpu_memory()

    test_results = evaluate_best_checkpoint(
        best_weights=best_weights,
        data=data,
        method=short_method,
        seed=seed,
        test_project=test_project,
    )

    summary_file = (
        Path(project)
        / "clean_final_summary.csv"
    )

    ensure_summary_file(summary_file)

    with summary_file.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            short_method,
            seed,
            epochs_completed,
            stop_epoch,
            (
                ""
                if meaningful_best_epoch is None
                else meaningful_best_epoch
            ),
            (
                ""
                if best_meaningful_fitness is None
                else f"{best_meaningful_fitness:.10f}"
            ),
            f"{training_time_hours:.6f}",
            f"{test_results['precision']:.10f}",
            f"{test_results['recall']:.10f}",
            f"{test_results['map50']:.10f}",
            f"{test_results['map5095']:.10f}",
            (
                ""
                if test_results["helmet_ap50"] is None
                else f"{test_results['helmet_ap50']:.10f}"
            ),
            (
                ""
                if test_results["no_helmet_ap50"] is None
                else f"{test_results['no_helmet_ap50']:.10f}"
            ),
            str(run_dir),
            str(best_weights),
        ])

    # Add test metrics to the run metadata.
    metadata["clean_test"] = test_results

    (
        run_dir
        / "research_experiment_metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 80)
    print("EXPERIMENT FINISHED SUCCESSFULLY")
    print("=" * 80)
    print(f"Method:  {short_method}")
    print(f"Seed:    {seed}")
    print(f"Summary: {summary_file}")
    print("=" * 80 + "\n")


# ============================================================
# CLI
# ============================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Final clean-split YOLOv8m "
            "SES / Fixed-ES-Delta / AES experiment."
        )
    )

    parser.add_argument(
        "--method",
        required=True,
        choices=[
            "standard",
            "fixed",
            "adaptive",
        ],
        help=(
            "standard = SES, "
            "fixed = Fixed-ES-Delta, "
            "adaptive = AES"
        ),
    )

    parser.add_argument(
        "--seed",
        required=True,
        type=int,
        choices=list(ALLOWED_SEEDS),
    )

    parser.add_argument(
        "--data",
        default=DEFAULT_DATA,
        type=str,
    )

    parser.add_argument(
        "--project",
        default=DEFAULT_PROJECT,
        type=str,
    )

    parser.add_argument(
        "--test-project",
        default=DEFAULT_TEST_PROJECT,
        type=str,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_arguments()

    data_path = Path(args.data)

    if not data_path.is_file():
        print("\nERROR: data_clean.yaml was not found:")
        print(data_path)
        print()
        sys.exit(1)

    Path(args.project).mkdir(
        parents=True,
        exist_ok=True,
    )

    Path(args.test_project).mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nDataset YAML confirmed:")
    print(data_path)

    print(
        "\nCUDA available:",
        torch.cuda.is_available(),
    )

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    run_experiment(
        method=args.method,
        seed=args.seed,
        data=str(data_path),
        project=args.project,
        test_project=args.test_project,
    )


if __name__ == "__main__":
    main()
