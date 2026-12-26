import pandas as pd

from .config import HORIZONS
from .runner import summary

ORDER = ["A_last_frame", "B_kalman", "C_ltx", "ceiling", "ceiling_vae"]
LABELS = {
    "A_last_frame": "A image figée", "B_kalman": "B Kalman", "C_ltx": "C LTX-Video",
    "ceiling": "plafond", "ceiling_vae": "plafond VAE",
}
COLORS = dict(zip(ORDER, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
MARKERS = dict(zip(ORDER, ["o", "s", "D", "^", "v"]))


def counts(rows):
    t = rows[rows["method"] == "B_kalman"].drop_duplicates(["seq", "window", "id"])
    by_scene = t.groupby("seq").agg(windows=("window", "nunique"), targets=("id", "size"))
    by_motion = t.groupby("motion").size().rename("targets")
    return by_scene, by_motion


def tables(rows, frames):
    return {
        "overall": summary(rows, frames),
        "motion": summary(rows, frames, by=("method", "horizon", "motion")),
        "scene": summary(rows, frames, by=("method", "seq", "horizon")),
    }


def per_seed(rows):
    g = rows.groupby(["method", "seed", "horizon"])
    return pd.DataFrame({"recall": g["found"].mean(), "err_median": g["err"].median()}).reset_index()


def curves(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ps = per_seed(rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    for ax, col, ylabel in (
        (axes[0], "recall", "piétons retrouvés (fraction)"),
        (axes[1], "err_median", "erreur médiane / hauteur de boîte"),
    ):
        ends = []
        for m in ORDER:
            d = ps[ps["method"] == m]
            if d.empty:
                continue
            agg = d.groupby("horizon")[col].agg(["mean", "min", "max"]).reindex(HORIZONS)
            ax.plot(agg.index, agg["mean"], color=COLORS[m], marker=MARKERS[m], lw=2, ms=6, label=LABELS[m])
            if d["seed"].nunique() > 1:
                ax.fill_between(agg.index, agg["min"], agg["max"], color=COLORS[m], alpha=0.15, lw=0)
            ends.append([float(agg["mean"].iloc[-1]), LABELS[m]])
        if col == "recall":
            ax.set_ylim(0, 1.02)
        else:
            ax.set_ylim(bottom=0)
        lo, hi = ax.get_ylim()
        for y, text in spread_labels(ends, 0.065 * (hi - lo)):
            ax.text(HORIZONS[-1] + 0.06, y, text, va="center", fontsize=8, color="#191919")
        ax.set_xticks(HORIZONS)
        ax.set_xlabel("temps depuis le masquage (s)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(HORIZONS[0] - 0.1, HORIZONS[-1] + 0.45)
        ax.grid(axis="y", color="#e5e5e5", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def spread_labels(ends, gap):
    ends = sorted(ends)
    ys = [e[0] for e in ends]
    for _ in range(50):
        moved = False
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < gap:
                mid = (ys[i] + ys[i - 1]) / 2
                ys[i - 1], ys[i] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    return [(y, e[1]) for y, e in zip(ys, ends)]


def pick_examples(rows, seed=0, h=2.0):
    c = rows[(rows["method"] == "C_ltx") & (rows["seed"] == seed) & (rows["horizon"] == h)]
    r = c.groupby(["seq", "window"])["found"].mean().sort_values()
    if r.empty:
        return []
    picks = [r.index[0], r.index[len(r) // 2], r.index[-1]]
    return [(k, float(r[k])) for k in dict.fromkeys(picks)]


def text_table(df, digits=3):
    return df.round(digits).to_string(na_rep="-")


def seed_spread(rows):
    ps = per_seed(rows)
    c = ps[ps["method"] == "C_ltx"]
    return c.pivot(index="horizon", columns="seed", values="recall")

