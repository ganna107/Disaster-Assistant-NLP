"""Evaluation metrics, dataset statistics and plots."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import f1_score, hamming_loss, precision_score, recall_score

from preprocessing import load_labels, load_splits

def evaluate(Y, P):
    kw = dict(zero_division=0)
    return {"micro_f1": f1_score(Y, P, average="micro", **kw), "macro_f1": f1_score(Y, P, average="macro", **kw),
            "micro_precision": precision_score(Y, P, average="micro", **kw),
            "micro_recall": recall_score(Y, P, average="micro", **kw),
            "macro_precision": precision_score(Y, P, average="macro", **kw),
            "macro_recall": recall_score(Y, P, average="macro", **kw),
            "hamming_loss": hamming_loss(Y, P)}


def best_threshold(Y, S):
    """One global decision threshold, chosen on the validation set (mean of micro and macro F1)."""
    grid = np.round(np.arange(0.05, 0.96, 0.025), 3)
    def score(t):
        P = S >= t
        return (f1_score(Y, P, average="micro", zero_division=0) + f1_score(Y, P, average="macro", zero_division=0)) / 2
    return float(max(grid, key=score))


@st.cache_data
def dataset_stats():
    labels = load_labels()
    data = load_splits(labels)
    pos = pd.DataFrame({k: d[labels].sum() for k, d in data.items()})
    lengths = data["train"]["message_raw"].str.split().str.len()
    return {"sizes": {k: len(d) for k, d in data.items()}, "pos": pos, "lengths": lengths, "n_labels": len(labels)}


def fig_bar(names, values, title, color="#0B1F3A", horizontal=True, highlight=None, xlabel=""):
    fig, ax = plt.subplots(figsize=(7, max(2.5, 0.28 * len(names) + 1)) if horizontal else (7, 3.6))
    colors = ["#D62839" if highlight and n in highlight else color for n in names]
    (ax.barh if horizontal else ax.bar)(names, values, color=colors)
    if horizontal:
        ax.invert_yaxis()
    ax.set_title(title, fontsize=11, color="#0B1F3A", loc="left", fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def fig_grouped(df, title, ylabel=""):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    df.plot(kind="bar", ax=ax, color=["#0B1F3A", "#2F5D9B", "#94A3B8", "#D62839"][:df.shape[1]], width=0.8, rot=20)
    ax.set_title(title, fontsize=11, color="#0B1F3A", loc="left", fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, float(df.values.max()) * 1.3)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def show_fig(fig):
    st.pyplot(fig)
    plt.close(fig)
