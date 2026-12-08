"""Evaluation benchmark script for AgriAI local model and Gemini photo triage.

Usage:
    python eval_pipeline.py --dataset ./eval_images [--use-gemini-triage]

Expected dataset layout:
    eval_images/
      rice_leaf_blast/*.jpg
      tomato_early_blight/*.png
      non_crop/*.jpg   (optional negative samples for non-plant guardrail check)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import core
import gemini_features

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def evaluate_dataset(dataset_dir: Path, *, use_gemini_triage: bool = False) -> dict[str, float]:
    """Run screening evaluation on a labeled folder and print metrics."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if use_gemini_triage and not api_key:
        raise RuntimeError("Set GEMINI_API_KEY when --use-gemini-triage is enabled.")

    total_crop = 0
    correct_crop = 0
    correct_label = 0
    total_non_crop = 0
    rejected_non_crop = 0
    latencies_ms: list[float] = []

    for label_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        expected_label = label_dir.name
        is_negative = expected_label == "non_crop"
        expected_crop = expected_label.split("_", 1)[0]

        for img_path in sorted(label_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            photo_bytes = img_path.read_bytes()
            started = time.perf_counter()

            triage = None
            if use_gemini_triage:
                triage = gemini_features.triage_crop_photo(api_key, photo_bytes)
                if is_negative:
                    total_non_crop += 1
                    if triage["is_crop_photo"] < 0.45:
                        rejected_non_crop += 1
                    latencies_ms.append((time.perf_counter() - started) * 1000)
                    continue

            if is_negative:
                total_non_crop += 1
                res = core.run_crop_model(photo_bytes, "auto")
                if "error" in res:
                    rejected_non_crop += 1
                latencies_ms.append((time.perf_counter() - started) * 1000)
                continue

            total_crop += 1
            res = core.run_crop_model(photo_bytes, "auto")
            latencies_ms.append((time.perf_counter() - started) * 1000)
            if "error" not in res:
                if res["crop"] == expected_crop:
                    correct_crop += 1
                if res["results"][0]["label"] == expected_label:
                    correct_label += 1

    avg_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    crop_acc = (correct_crop / total_crop) if total_crop else 0.0
    label_acc = (correct_label / total_crop) if total_crop else 0.0
    rejection_rate = (rejected_non_crop / total_non_crop) if total_non_crop else 0.0

    print(f"Crop samples evaluated : {total_crop}")
    print(f"Crop top-1 accuracy    : {crop_acc:.1%}")
    print(f"Disease top-1 accuracy : {label_acc:.1%}")
    print(f"Non-crop samples       : {total_non_crop} (rejected: {rejection_rate:.1%})")
    print(f"Mean latency           : {avg_ms:.1f} ms")
    return {
        "total_crop": total_crop,
        "crop_accuracy": crop_acc,
        "label_accuracy": label_acc,
        "total_non_crop": total_non_crop,
        "non_crop_rejection_rate": rejection_rate,
        "mean_latency_ms": avg_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AgriAI crop & disease screening.")
    parser.add_argument("--dataset", required=True, type=Path, help="Path to labeled image folders.")
    parser.add_argument("--use-gemini-triage", action="store_true", help="Include gemini-decision-1 guardrail.")
    args = parser.parse_args()
    evaluate_dataset(args.dataset, use_gemini_triage=args.use_gemini_triage)


if __name__ == "__main__":
    main()
