"""Export compact numeric metrics from the model metadata for DVC comparisons."""

import json
from pathlib import Path
from typing import Any

from telecom_churn.exception import TelecomChurnError

MODEL_METADATA_PATH = Path("models/churn_model.json")
METRICS_PATH = Path("reports/churn_metrics.json")


def export_metrics(
    metadata_path: Path = MODEL_METADATA_PATH,
    metrics_path: Path = METRICS_PATH,
) -> None:
    """Write selected cross-validation and holdout numbers as a small JSON file."""
    try:
        metadata: Any = json.loads(metadata_path.read_text(encoding="utf-8"))
        results = metadata["results"]
        selected_model = results["selected_model"]
        cv_metrics = results["cross_validation"][selected_model]
        holdout = results["holdout"]
        metrics = {
            "cv_average_precision": float(cv_metrics["average_precision"]),
            "holdout_average_precision": float(holdout["average_precision"]),
            "holdout_roc_auc": float(holdout["roc_auc"]),
            "holdout_f1": float(holdout["f1"]),
            "holdout_f_beta": float(holdout["f_beta"]),
            "decision_threshold": float(holdout["threshold"]),
        }
    except (OSError, UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise TelecomChurnError(
            f"Could not extract DVC metrics from {metadata_path}: {exc}"
        ) from exc

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    export_metrics()
