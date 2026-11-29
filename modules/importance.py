"""Оценка важности признаков для моделей регрессии."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Считает R², MAE и RMSE."""
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
    }


def permutation_importance_table(
    pipeline,
    X,
    y,
    n_repeats: int = 10,
    random_state: int = 42,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Считает permutation importance сразу по R^2, MAE и RMSE."""
    # перемешивает raw колонки, пересчитывает флаги, другие параметры
    result = permutation_importance(
        pipeline,
        X,
        y,
        scoring={
            "RMSE": "neg_root_mean_squared_error",
            "MAE": "neg_mean_absolute_error",
            "R2": "r2",
        },
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    table = pd.DataFrame({
        "feature": list(X.columns),
        "RMSE_increase": result["RMSE"].importances_mean,
        "RMSE_std": result["RMSE"].importances_std,
        "MAE_increase": result["MAE"].importances_mean,
        "MAE_std": result["MAE"].importances_std,
        "R2_decrease": result["R2"].importances_mean,
        "R2_std": result["R2"].importances_std,
    })

    return (
        table
        .sort_values("RMSE_increase", ascending=False)
        .reset_index(drop=True)
    )


def group_permutation_importance_table(
    pipeline,
    X,
    y,
    groups: dict[str, list[str]],
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Перемешивает группы признаков целиком и считает изменение метрик."""
    random_generator = np.random.default_rng(random_state)
    source_data = X.reset_index(drop=True)
    baseline_metrics = regression_metrics(y, pipeline.predict(source_data))

    rows = []

    for group_name, group_columns in groups.items():
        available_columns = [
            column for column in group_columns
            if column in source_data.columns
        ]
        if not available_columns:
            continue

        rmse_deltas = []
        mae_deltas = []
        r2_deltas = []

        for _ in range(n_repeats):
            shuffled_row_order = random_generator.permutation(len(source_data))
            permuted_data = source_data.copy()

            # для порядка строк в группе, иначе ломается связь с target
            for column in available_columns:
                permuted_data[column] = (
                    source_data[column]
                    .to_numpy()[shuffled_row_order]
                )

            permuted_metrics = regression_metrics(
                y,
                pipeline.predict(permuted_data),
            )
            rmse_deltas.append(
                permuted_metrics["RMSE"] - baseline_metrics["RMSE"]
            )
            mae_deltas.append(
                permuted_metrics["MAE"] - baseline_metrics["MAE"]
            )
            r2_deltas.append(
                baseline_metrics["R2"] - permuted_metrics["R2"]
            )

        rows.append({
            "group": group_name,
            "features": ", ".join(available_columns),
            "RMSE_increase": float(np.mean(rmse_deltas)),
            "RMSE_std": float(np.std(rmse_deltas)),
            "MAE_increase": float(np.mean(mae_deltas)),
            "MAE_std": float(np.std(mae_deltas)),
            "R2_decrease": float(np.mean(r2_deltas)),
            "R2_std": float(np.std(r2_deltas)),
        })

    return (
        pd.DataFrame(rows)
        .sort_values("RMSE_increase", ascending=False)
        .reset_index(drop=True)
    )
