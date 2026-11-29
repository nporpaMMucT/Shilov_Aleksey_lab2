"""Прогноз стоимости аренды на сырой тестовой выборке."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from modules.data import TARGET, clean_rent_target, load_rent_data

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"


def predict(model, data: pd.DataFrame):
    """Возвращает прогнозы по сырым признакам без целевой колонки."""
    features = data.drop(columns=[TARGET], errors="ignore")
    return model.predict(features)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict rent from a raw CSV file.",
    )
    parser.add_argument(
        "--test_path",
        required=True,
        help="Path to the raw test CSV.",
    )
    parser.add_argument(
        "--model_path",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the saved Pipeline.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    test_path = Path(args.test_path).expanduser().resolve()
    model_path = Path(args.model_path).expanduser().resolve()

    if not test_path.is_file():
        raise FileNotFoundError(f"Test file not found: {test_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    model = joblib.load(model_path)
    test_data = load_rent_data(test_path)

    if TARGET not in test_data.columns:
        raise ValueError(f"Target column {TARGET} is missing in the test file.")

    predictions = predict(model, test_data).round(2)

    result = test_data.copy()
    result["predict"] = predictions

    predictions_path = test_path.with_name(
        f"{test_path.stem}_predicts.csv"
    )
    result.to_csv(
        predictions_path,
        sep=";",
        decimal=",",
        index=False,
        date_format="%d.%m.%Y",
        encoding="utf-8",
    )

    y_true = clean_rent_target(test_data[TARGET])
    if y_true.isna().any():
        raise ValueError(
            f"Target column {TARGET} contains empty or invalid values."
        )

    metrics = {
        "R2": float(r2_score(y_true, predictions)),
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(root_mean_squared_error(y_true, predictions)),
    }

    metrics_path = test_path.with_name(
        f"{test_path.stem}_metrics.txt"
    )
    metrics_path.write_text(
        "R2={R2:.6f}|MAE={MAE:.2f}|RMSE={RMSE:.2f}\n".format(**metrics),
        encoding="utf-8",
    )

    print(f"Model: {model_path}")
    print(f"Test: {test_path} ({len(test_data)} rows)")
    print(
        "R2={R2:.6f} | MAE={MAE:.2f} | RMSE={RMSE:.2f}".format(**metrics)
    )
    print(f"Predictions: {predictions_path}")
    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
