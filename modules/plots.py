"""Повторно используемые графики для ноутбуков."""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns


def setup_style() -> None:
    """Единый стиль графиков во всех ноутбуках."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.labelsize"] = 10


def money_fmt(value, position=None) -> str:
    """Деньги на осях: 75000 -> '75 тыс', 1000000 -> '1.0 млн'."""
    if abs(value) >= 1e6:
        return f"{value / 1e6:.1f} млн"
    if abs(value) >= 1e4:
        return f"{value / 1e3:.0f} тыс"
    if abs(value) >= 1e3:
        return f"{value / 1e3:.1f} тыс"
    return f"{value:.0f}"


def set_money_axis(ax, axis: str = "x") -> None:
    """Ставит денежный формат на выбранную ось."""
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_formatter(mticker.FuncFormatter(money_fmt))


def plot_target_overview(target, area=None, bins: int = 50, figsize=(16, 4)):
    """Показывает распределение target, связь с площадью и цену за м²."""
    frame = pd.DataFrame({"target": target, "area": area})

    if area is None:
        fig, axes = plt.subplots(1, 1, figsize=(8, 4))
        axes = [axes]
    else:
        fig, axes = plt.subplots(1, 3, figsize=figsize)

    target_values = frame["target"].dropna()
    sns.histplot(target_values, bins=bins, kde=True, ax=axes[0], color="steelblue")
    axes[0].axvline(
        target_values.median(),
        color="firebrick",
        linestyle="--",
        label=f"медиана {target_values.median():,.0f}",
    )
    axes[0].set_title("Распределение аренды")
    axes[0].set_xlabel("Аренда, ₽/мес")
    axes[0].legend()
    set_money_axis(axes[0], "x")

    if area is not None:
        valid = frame.dropna(subset=["target", "area"])
        sns.scatterplot(
            data=valid,
            x="area",
            y="target",
            alpha=0.35,
            s=15,
            ax=axes[1],
            color="steelblue",
        )
        axes[1].set_title("Цена и площадь")
        axes[1].set_xlabel("Площадь, м²")
        axes[1].set_ylabel("Аренда, ₽/мес")
        set_money_axis(axes[1], "y")

        price_per_m2 = (valid["target"] / valid["area"]).replace(
            [np.inf, -np.inf], np.nan
        ).dropna()
        sns.histplot(
            price_per_m2,
            bins=bins,
            kde=True,
            ax=axes[2],
            color="seagreen",
        )
        axes[2].axvline(
            price_per_m2.median(),
            color="firebrick",
            linestyle="--",
            label=f"медиана {price_per_m2.median():,.0f}",
        )
        axes[2].set_title("Цена за м²")
        axes[2].set_xlabel("₽/м²")
        axes[2].legend()

    fig.tight_layout()
    plt.show()


def plot_box_by(
    frame: pd.DataFrame,
    value_col: str,
    category_cols: list[str],
    ncols: int = 3,
    ylabel: str | None = None,
    title: str | None = None,
    showfliers: bool = False,
):
    """Рисует boxplot значения по нескольким категориальным признакам."""
    nrows = int(np.ceil(len(category_cols) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(16, 4 * nrows),
    )
    axes = np.ravel(axes)

    for ax, column in zip(axes, category_cols):
        order = (
            frame.groupby(column, observed=True)[value_col]
            .median()
            .sort_values()
            .index
        )
        sns.boxplot(
            data=frame,
            x=column,
            y=value_col,
            order=order,
            showfliers=showfliers,
            ax=ax,
            color="steelblue",
        )
        group_count = int(frame[column].notna().sum())
        ax.set_title(f"{column} (n={group_count})")
        ax.set_xlabel("")
        ax.set_ylabel(ylabel or value_col)
        ax.tick_params(axis="x", rotation=45)
        set_money_axis(ax, "y")

    for ax in axes[len(category_cols):]:
        ax.set_visible(False)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def plot_corr_heatmap(
    corr,
    title: str | None = None,
    figsize=(12, 10),
    annot: bool | None = None,
    fmt: str = ".2f",
):
    """Рисует тепловую карту корреляций."""
    corr = pd.DataFrame(corr)
    if annot is None:
        annot = corr.shape[0] <= 20

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=figsize)

    sns.heatmap(
        corr,
        mask=mask,
        annot=annot,
        fmt=fmt,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        annot_kws={"fontsize": 8},
        ax=ax,
    )

    if title:
        ax.set_title(title, pad=12)
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    plt.show()
