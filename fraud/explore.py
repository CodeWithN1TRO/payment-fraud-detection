"""Reproducible EDA, limited to the training period."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .data import load, split
from .schema import REPORTS

INK, MUTED, BLUE, ROSE = "#132c43", "#50657c", "#126cbe", "#bd424e"


def explore(frame, source, reports=REPORTS):
    train, _, _ = split(frame)
    reports.mkdir(parents=True, exist_ok=True)
    profile = dict(
        source,
        retained_rows=len(frame),
        removed_rows=source["raw_rows"] - len(frame),
        train_rows=len(train),
        frauds=int(train.Class.sum()),
        rate=float(train.Class.mean()),
        start=int(train.Time.min()),
        end=int(train.Time.max()),
        amount={},
    )
    hours = train.groupby((train.Time // 3600).astype(int)).Class.agg(
        ["count", "sum", "mean"]
    )
    hours.columns = ["rows", "frauds", "fraud_rate"]
    hours.index.name = "elapsed_hour"
    hours["frauds"] = hours.frauds.astype(int)
    hours.to_csv(reports / "hourly.csv")
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "font.size": 10,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.73, bottom=0.22, wspace=0.29)
    fig.text(
        0.032,
        0.90,
        "Payment patterns in the training window",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.032,
        0.82,
        f"{len(train):,} unique inputs     /     {profile['frauds']} frauds ({profile['rate']:.3%})     /     {train.Time.max() / 3600:.1f} elapsed hours",
        color=MUTED,
        fontsize=11,
    )
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e5ebf1")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.yaxis.set_major_formatter(
            PercentFormatter(1, decimals=1 if ax is axes[1] else 0)
        )
    for label, cls, color in [("Legitimate", 0, BLUE), ("Fraud", 1, ROSE)]:
        values = train.loc[train.Class == cls, "Amount"]
        profile["amount"][label] = {
            k: float(v)
            for k, v in values.describe(
                percentiles=[0.25, 0.5, 0.75, 0.95, 0.99]
            ).items()
        }
        profile["amount"][label]["zero_count"] = int((values == 0).sum())
        x = np.sort(values.to_numpy())
        axes[0].step(
            x,
            np.arange(1, len(x) + 1) / len(x),
            where="post",
            linewidth=2.2,
            color=color,
            label=f"{label}  ·  median {values.median():.2f}",
        )
    axes[0].set_xscale("symlog", linthresh=1)
    axes[0].set_xticks(
        [0, 1, 10, 100, 1000, 10000], ["0", "1", "10", "100", "1k", "10k"]
    )
    axes[0].set_xlim(left=0)
    axes[0].set_xlabel("Amount  (log scale above 1)", labelpad=10)
    axes[0].set_ylabel("Share at or below amount")
    axes[0].legend(frameon=False, loc="lower right", fontsize=9)
    axes[1].bar(hours.index, hours.fraud_rate, color=BLUE, width=0.78)
    axes[1].axhline(
        profile["rate"], color=ROSE, ls="--", lw=1.6, label="Training average"
    )
    axes[1].set_ylabel("Fraud rate")
    axes[1].set_xlabel("Elapsed hour  (last hour partial)", labelpad=10)
    axes[1].legend(frameon=False, loc="upper center", fontsize=9)
    fig.savefig(reports / "exploration.png", dpi=150)
    plt.close(fig)
    (reports / "exploration.json").write_text(json.dumps(profile, indent=2) + "\n")
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    explore(*load())
