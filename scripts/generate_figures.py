"""
Reproducible publication-quality figure generator for AHIM manuscript.

Generates all 4 figures in vector PDF, SVG, and 300-dpi PNG formats:
  - fig1_architecture : 32-island MPI ring & epoch-end rank-reward bandit loop
  - fig2_convergence  : 2x4 mean convergence curves (f3, f5, f14, f28; D=50 & D=100)
  - fig3_allocation   : 2x4 stacked-area island allocation dynamics across epochs
  - fig4_final_shares : Two-panel heatmap (D=50 & D=100) of late-stage algorithm shares

Usage
-----
    python scripts/generate_figures.py [--results results] [--outdir figures]
"""
import argparse
import csv
import glob
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# Consistent Okabe-Ito colorblind-safe & grayscale-distinguishable palette
# Luminance ordering: DE (dark) < ARO (med-dark) < TLBO (medium) < ABC (light)
ALG_ORDER = ["ABC", "DE", "TLBO", "ARO"]
STACK_ORDER = ["DE", "ARO", "TLBO", "ABC"]

ALG_COLORS = {
    "DE":   "#004488",  # deep blue (L ~ 0.25)
    "ARO":  "#CC3311",  # vermilion (L ~ 0.42)
    "TLBO": "#009E73",  # teal green (L ~ 0.56)
    "ABC":  "#E69F00",  # amber/orange (L ~ 0.69)
}

ALG_HATCHES = {
    "DE":   "",
    "ARO":  "///",
    "TLBO": "...",
    "ABC":  "xxx",
}

MODEL_STYLES = {
    "AHIM":   dict(color="#004488", linestyle="-",  linewidth=2.0, marker="o", markersize=4.5, markevery=250, label="AHIM"),
    "HIM":    dict(color="#CC3311", linestyle="--", linewidth=1.6, marker="s", markersize=4.2, markevery=250, label="HIM"),
    "AHIM-R": dict(color="#009E73", linestyle=":",  linewidth=1.8, marker="^", markersize=4.6, markevery=250, label="AHIM-R"),
}

CLASSES = [
    ("Unimodal\n($f_1, f_3$)",          [1, 3]),
    ("Multimodal\n($f_4$–$f_{10}$)",    list(range(4, 11))),
    ("Hybrid\n($f_{11}$–$f_{20}$)",     list(range(11, 21))),
    ("Composition\n($f_{21}$–$f_{30}$)", list(range(21, 31))),
]

ALL_FUNCS = [1] + list(range(3, 31))


def setup_matplotlib():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def save_all_formats(fig, outdir, stem):
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        kw = {"dpi": 300} if ext == "png" else {}
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"), bbox_inches="tight", **kw)
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,svg,png}} -> {outdir}")


# ---------------------------------------------------------------------------
# Figure 1: AHIM Architecture & Epoch-End Bandit Feedback Loop
# ---------------------------------------------------------------------------
def make_fig1(outdir):
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    # ---- Left panel container: 32-Island MPI Ring ----
    left_box = FancyBboxPatch(
        (0.15, 0.25), 5.05, 4.90,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#F8F9FA", edgecolor="#9AA5B1", linewidth=1.1,
    )
    ax.add_patch(left_box)
    ax.text(
        2.675, 4.92,
        "Distributed 32-Island MPI Ring ($P = 32$)",
        ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1F2933",
    )

    cx, cy, R = 2.675, 3.00, 1.40
    # Show 10 representative nodes around the ring (ranks 0..6, ellipsis, 30, 31)
    ring_items = [
        (0, "0", "DE"),
        (1, "1", "ARO"),
        (2, "2", "TLBO"),
        (3, "3", "ABC"),
        (4, "4", "DE"),
        (5, "5", "ARO"),
        (6, "6", "DE"),
        (7, "···", None),
        (8, "30", "TLBO"),
        (9, "31", "ABC"),
    ]
    n_slots = len(ring_items)
    node_r = 0.24
    angles = [np.pi / 2 - 2 * np.pi * k / n_slots for k in range(n_slots)]
    coords = [(cx + R * np.cos(a), cy + R * np.sin(a)) for a in angles]

    # Draw clockwise migration arcs between adjacent ring nodes
    for k in range(n_slots):
        k_next = (k + 1) % n_slots
        x1, y1 = coords[k]
        x2, y2 = coords[k_next]
        dx, dy = x2 - x1, y2 - y1
        dist = np.hypot(dx, dy)
        shrink = (node_r + 0.04) / dist
        sx, sy = x1 + dx * shrink, y1 + dy * shrink
        ex, ey = x2 - dx * shrink, y2 - dy * shrink
        ls = "--" if (ring_items[k][2] is None or ring_items[k_next][2] is None) else "-"
        arrow = FancyArrowPatch(
            (sx, sy), (ex, ey),
            connectionstyle="arc3,rad=-0.16",
            arrowstyle="-|>,head_length=5,head_width=3.2",
            color="#475569", linewidth=1.25, linestyle=ls, zorder=2,
        )
        ax.add_patch(arrow)

    # Draw island circles
    for (idx, lbl, alg), (nx, ny) in zip(ring_items, coords):
        if alg is None:
            ax.text(nx, ny, "···", ha="center", va="center", fontsize=15, fontweight="bold", color="#475569", zorder=4)
            continue
        fc = ALG_COLORS[alg]
        ec = "#111827" if idx == 0 else "#1F2933"
        lw = 2.2 if idx == 0 else 1.1
        circ = patches.Circle(
            (nx, ny), node_r, facecolor=fc, edgecolor=ec,
            linewidth=lw, hatch=ALG_HATCHES[alg], zorder=3,
        )
        ax.add_patch(circ)
        txt_col = "#FFFFFF" if alg in ("DE", "ARO") else "#111827"
        sub = "r0*" if idx == 0 else f"r{lbl}"
        ax.text(
            nx, ny, sub, ha="center", va="center", fontsize=8.0, fontweight="bold",
            color=txt_col, zorder=5,
            bbox=dict(boxstyle="round,pad=0.06", facecolor=fc, edgecolor="none", alpha=0.85),
        )

    # Center text inside ring
    ax.text(
        cx, cy + 0.30,
        "Unidirectional Ring\nrank → (rank + 1) mod 32",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color="#1F2933",
    )
    ax.text(
        cx, cy - 0.28,
        "MPI Sendrecv (MI = 50 iters)\n49 migrations; top m = 10\nElitist + duplicate-free",
        ha="center", va="center", fontsize=7.3, color="#334E68",
    )

    # Legend for 4 algorithms at bottom of left panel
    ax.text(0.42, 0.94, "Algorithm Pool ($n_{\\mathrm{pop}}=100$ FE/iter):", fontsize=8.1, fontweight="bold", color="#1F2933")
    lx = 0.42
    for alg in ALG_ORDER:
        rect = patches.Rectangle(
            (lx, 0.54), 0.25, 0.23, facecolor=ALG_COLORS[alg], edgecolor="#1F2933",
            linewidth=0.9, hatch=ALG_HATCHES[alg],
        )
        ax.add_patch(rect)
        ax.text(lx + 0.32, 0.655, alg, va="center", ha="left", fontsize=8.3, fontweight="bold", color="#1F2933")
        lx += 1.18
    ax.text(2.675, 0.36, "*rank 0 hosts both its own island and the centralized bandit allocator", ha="center", va="center", fontsize=7.0, style="italic", color="#52606D")

    # ---- Right panel container: Epoch-End Bandit Feedback Loop ----
    right_box = FancyBboxPatch(
        (6.05, 0.25), 5.30, 4.90,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor="#F8F9FA", edgecolor="#9AA5B1", linewidth=1.1,
    )
    ax.add_patch(right_box)
    ax.text(
        8.70, 4.92,
        "Epoch-End Bandit Loop (rank 0, every $E = 100$ iters)",
        ha="center", va="center", fontsize=9.6, fontweight="bold", color="#1F2933",
    )

    steps = [
        (4.18, "#EBF5FB", "#004488",
         "1. Gather Epoch Statistics (MPI_Gather → rank 0)",
         "Per island: (alg, own-step relative gain, end-of-epoch best cost)\nNote: Migrant-induced improvements are excluded from gain."),
        (3.26, "#FEF9E7", "#B7791F",
         "2. Two-Component Rank Reward (w = 0.5)",
         r"$r_i^{(e)} = (1 - w)\,\mathrm{rank}_{\mathrm{imp}}(i) + w\,\mathrm{rank}_{\mathrm{cost}}(i) \in [0, 1]$"),
        (2.38, "#E8F8F5", "#009E73",
         "3. Arm-Averaged Value Update (α = 0.3, Q₀ = 0.5)",
         r"$Q_e(a) \leftarrow (1 - \alpha)\,Q_{e-1}(a) + \alpha\,\mathrm{mean}\{r_i^{(e)} : \mathrm{alg}_i = a\}$"),
        (1.50, "#FDEDEC", "#CC3311",
         "4. Annealed Softmax & Deterministic Quotas",
         r"$p_e(a) = \mathrm{softmax}(Q_e/\tau_e),\;\tau_e: 0.20 \to 0.10$; largest-remainder + $n_{\min}=2$"),
        (0.62, "#F3E8FF", "#5B21B6",
         "5. Minimum-Churn Assignment (MPI_Bcast)",
         "Top-reward islands keep algorithm; reassigned islands preserve\npopulation and reset only auxiliary state via on_enter()."),
    ]

    box_w, box_h, bx = 4.90, 0.70, 6.25
    for idx, (yc, fc, ec, title, desc) in enumerate(steps):
        bp = FancyBboxPatch(
            (bx, yc - box_h / 2), box_w, box_h,
            boxstyle="round,pad=0.03,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=1.25, zorder=3,
        )
        ax.add_patch(bp)
        ax.text(bx + 0.12, yc + 0.17, title, ha="left", va="center", fontsize=8.1, fontweight="bold", color="#111827", zorder=4)
        ax.text(bx + 0.12, yc - 0.13, desc, ha="left", va="center", fontsize=7.4, color="#1F2933", zorder=4)
        if idx < len(steps) - 1:
            next_yc = steps[idx + 1][0]
            arr = FancyArrowPatch(
                (bx + box_w / 2, yc - box_h / 2 - 0.01),
                (bx + box_w / 2, next_yc + box_h / 2 + 0.01),
                arrowstyle="-|>,head_length=5,head_width=3.2",
                color="#334E68", linewidth=1.25, zorder=4,
            )
            ax.add_patch(arr)

    # Connecting MPI arrows between Left Ring and Right Loop
    top_conn = FancyArrowPatch(
        (5.22, 4.18), (6.24, 4.18),
        arrowstyle="-|>,head_length=6,head_width=3.8",
        color="#004488", linewidth=1.8, linestyle="-", zorder=5,
    )
    ax.add_patch(top_conn)
    ax.text(5.73, 4.44, "MPI_Gather\n(24 epochs)", ha="center", va="center", fontsize=7.7, fontweight="bold", color="#004488")

    bot_conn = FancyArrowPatch(
        (6.24, 0.62), (5.22, 0.62),
        arrowstyle="-|>,head_length=6,head_width=3.8",
        color="#5B21B6", linewidth=1.8, linestyle="-", zorder=5,
    )
    ax.add_patch(bot_conn)
    ax.text(5.73, 0.90, "MPI_Bcast\n(new algs)", ha="center", va="center", fontsize=7.7, fontweight="bold", color="#5B21B6")

    save_all_formats(fig, outdir, "fig1_architecture")


# ---------------------------------------------------------------------------
# Figure 2: Mean Convergence Curves (2 rows x 4 cols)
# ---------------------------------------------------------------------------
def load_curve(filepath):
    curve = []
    in_curve = False
    with open(filepath, "r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("En iyi sonucun iterasyon adımları") or s.startswith("Mean convergence curve"):
                in_curve = True
                continue
            if in_curve and s:
                curve.append(float(s))
    return np.asarray(curve, dtype=np.float64)


def make_fig2(results_dir, outdir):
    funcs = [
        ("f3",  r"$f_3$ (Unimodal)"),
        ("f5",  r"$f_5$ (Multimodal)"),
        ("f14", r"$f_{14}$ (Hybrid)"),
        ("f28", r"$f_{28}$ (Composition)"),
    ]
    dims = [("D50", r"$D = 50$"), ("D100", r"$D = 100$")]
    models = [("AHIM", "04_AHIM"), ("HIM", "03_HIM"), ("AHIM-R", "05_AHIM-R")]

    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.6), sharex=True)
    iters = np.arange(1, 2501)

    for r_idx, (d_key, d_lbl) in enumerate(dims):
        for c_idx, (f_code, f_title) in enumerate(funcs):
            ax = axes[r_idx, c_idx]
            for m_name, sub in models:
                pat = os.path.join(results_dir, d_key, sub, f"{f_code}_*_rate-10_*.txt")
                matches = glob.glob(pat)
                if len(matches) != 1:
                    raise FileNotFoundError(f"Expected 1 file for {pat}, found {matches}")
                y = np.maximum(load_curve(matches[0]), 1e-12)
                ax.plot(iters, y, **MODEL_STYLES[m_name])

            ax.set_yscale("log")
            ax.set_xlim(0, 2500)
            ax.set_xticks([0, 500, 1000, 1500, 2000, 2500])
            ax.grid(True, which="major", linestyle="--", linewidth=0.45, alpha=0.45)
            for ep in range(100, 2500, 100):
                ax.axvline(ep, color="#CBD5E1", linewidth=0.3, alpha=0.35, zorder=0)

            if r_idx == 0:
                ax.set_title(f_title, fontweight="bold", pad=6)
            if r_idx == 1:
                ax.set_xlabel("Iteration")
            if c_idx == 0:
                ax.set_ylabel(f"{d_lbl}\nMean Best Error (log)")

            # Zoomed inset for D=100 f28 late convergence (makes AHIM < HIM < AHIM-R clearly visible)
            if d_key == "D100" and f_code == "f28":
                ins = ax.inset_axes([0.38, 0.42, 0.58, 0.50])
                for m_name, sub in models:
                    pat = os.path.join(results_dir, d_key, sub, f"{f_code}_*_rate-10_*.txt")
                    y_ins = load_curve(glob.glob(pat)[0])
                    st = dict(MODEL_STYLES[m_name])
                    st["markevery"] = 300
                    st["markersize"] = 3.2
                    st["linewidth"] = 1.4
                    ins.plot(iters[1499:], y_ins[1499:], **st)
                ins.set_xlim(1500, 2500)
                ins.set_xticks([1500, 2000, 2500])
                ins.tick_params(labelsize=6.8)
                ins.grid(True, linestyle="--", linewidth=0.35, alpha=0.45)
                ins.set_title("Iter. 1500–2500", fontsize=7.0, pad=2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=3, frameon=True,
        facecolor="white", edgecolor="#CBD5E1", bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_all_formats(fig, outdir, "fig2_convergence")


# ---------------------------------------------------------------------------
# Figure 3: Island Allocation Dynamics Across Epochs (2 rows x 4 cols)
# ---------------------------------------------------------------------------
def load_learning_series(results_dir, dim_key, n_epochs=25):
    """Return {fno: np.ndarray(n_epochs, 4)} in ALG_ORDER (ABC, DE, TLBO, ARO) as percentages."""
    folder = os.path.join(results_dir, dim_key, "04_AHIM")
    series = {}
    for path in sorted(glob.glob(os.path.join(folder, "*_ogrenme.csv")) + glob.glob(os.path.join(folder, "*_learning.csv"))):
        m = re.match(r"f(\d+)_", os.path.basename(path))
        if not m:
            continue
        fno = int(m.group(1))
        with open(path, "r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        arr = np.zeros((len(rows), 4), dtype=np.float64)
        for i, row in enumerate(rows):
            vals = []
            for a in ALG_ORDER:
                col = f"ada_{a}" if f"ada_{a}" in row else f"islands_{a}"
                vals.append(float(row[col]))
            s = sum(vals)
            arr[i] = [100.0 * v / s for v in vals] if s > 0 else [25.0] * 4
        # Carry forward final observed epoch for early-stopped functions (f9 at D=50, 18 epochs)
        if len(rows) < n_epochs:
            pad = np.repeat(arr[-1:, :], n_epochs - len(rows), axis=0)
            arr_full = np.vstack([arr, pad])
        else:
            arr_full = arr[:n_epochs]
        series[fno] = (arr, arr_full)  # (raw_epochs, padded_25)
    return series


def make_fig3(results_dir, outdir):
    dims = [("D50", r"$D = 50$"), ("D100", r"$D = 100$")]
    epochs = np.arange(0, 2500, 100)  # start iteration of epochs 1..25

    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.5), sharex=True, sharey=True)

    for r_idx, (d_key, d_lbl) in enumerate(dims):
        ser = load_learning_series(results_dir, d_key)
        for c_idx, (cls_title, f_list) in enumerate(CLASSES):
            ax = axes[r_idx, c_idx]
            mean_pct = np.mean([ser[f][1] for f in f_list], axis=0)  # (25, 4) in ALG_ORDER

            # Stack in STACK_ORDER: DE, ARO, TLBO, ABC
            ys = [mean_pct[:, ALG_ORDER.index(a)] for a in STACK_ORDER]
            polys = ax.stackplot(
                epochs, ys,
                colors=[ALG_COLORS[a] for a in STACK_ORDER],
                edgecolor="#1F2933", linewidth=0.45, alpha=0.92,
                labels=STACK_ORDER,
            )
            for poly, a in zip(polys, STACK_ORDER):
                if ALG_HATCHES[a]:
                    poly.set_hatch(ALG_HATCHES[a])

            ax.axhline(25, color="#FFFFFF", linestyle=":", linewidth=0.6, alpha=0.6)
            ax.axhline(50, color="#FFFFFF", linestyle=":", linewidth=0.6, alpha=0.6)
            ax.axhline(75, color="#FFFFFF", linestyle=":", linewidth=0.6, alpha=0.6)
            ax.set_xlim(0, 2400)
            ax.set_ylim(0, 100)
            ax.set_xticks([0, 600, 1200, 1800, 2400])
            ax.set_yticks([0, 25, 50, 75, 100])

            if r_idx == 0:
                ax.set_title(cls_title, fontweight="bold", pad=6)
            if r_idx == 1:
                ax.set_xlabel("Iteration")
            if c_idx == 0:
                ax.set_ylabel(f"{d_lbl}\nIsland Share (%)")

    # Legend in ALG_ORDER (or STACK_ORDER reversed to match visual top-to-bottom stack)
    legend_handles = [
        patches.Patch(facecolor=ALG_COLORS[a], edgecolor="#1F2933", hatch=ALG_HATCHES[a], label=a)
        for a in reversed(STACK_ORDER)
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", ncol=4, frameon=True,
        facecolor="white", edgecolor="#CBD5E1", bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_all_formats(fig, outdir, "fig3_allocation_dynamics")


# ---------------------------------------------------------------------------
# Figure 4: End-of-Run (Last-Fifth) Algorithm Shares Heatmap (D=50 & D=100)
# ---------------------------------------------------------------------------
def make_fig4(results_dir, outdir):
    highlight_funcs = {3, 18, 22, 26}
    mats = {}
    for d_key in ("D50", "D100"):
        ser = load_learning_series(results_dir, d_key)
        mat = np.zeros((len(ALL_FUNCS), 4), dtype=np.float64)
        for idx, fno in enumerate(ALL_FUNCS):
            raw = ser[fno][0]
            tail = raw[-max(1, len(raw) // 5):]  # Exact last-fifth average matching Section 5.4
            mat[idx] = tail.mean(axis=0)
        mats[d_key] = mat

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 9.6), sharey=True)
    vmax = max(mats["D50"].max(), mats["D100"].max(), 65.0)
    cmap = plt.get_cmap("YlGnBu")

    # Class divider indices (after f3 -> idx 1.5; after f10 -> idx 8.5; after f20 -> idx 18.5)
    dividers = [1.5, 8.5, 18.5]
    class_spans = [
        ("Unimodal",    0.5),
        ("Multimodal",  5.0),
        ("Hybrid",      13.5),
        ("Composition", 23.5),
    ]

    im = None
    for ax_idx, (d_key, title) in enumerate([("D50", r"$D = 50$"), ("D100", r"$D = 100$")]):
        ax = axes[ax_idx]
        mat = mats[d_key]
        im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0, vmax=vmax)

        ax.set_xticks(range(4))
        ax.set_xticklabels(ALG_ORDER, fontweight="bold")
        ax.xaxis.tick_top()
        ax.set_title(title, fontweight="bold", pad=22, fontsize=10.5)

        # Cell text annotations
        for i in range(mat.shape[0]):
            best_j = int(np.argmax(mat[i]))
            for j in range(4):
                val = mat[i, j]
                txt_col = "#FFFFFF" if val >= 0.52 * vmax else "#111827"
                fw = "bold" if j == best_j else "normal"
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=7.8, color=txt_col, fontweight=fw)

        # Class separator lines
        for dline in dividers:
            ax.axhline(dline, color="#111827", linewidth=1.3)

        # Subtle cell grid
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(ALL_FUNCS), 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=0.5, alpha=0.6)
        ax.tick_params(which="minor", bottom=False, left=False, top=False)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#334E68")
            sp.set_linewidth(0.8)

    # Y-axis function labels (bold for Section 5.4 highlighted examples)
    axes[0].set_yticks(range(len(ALL_FUNCS)))
    y_labels = [f"$f_{{{f}}}$*" if f in highlight_funcs else f"$f_{{{f}}}$" for f in ALL_FUNCS]
    axes[0].set_yticklabels(y_labels, fontsize=8.3)
    for tick, fno in zip(axes[0].get_yticklabels(), ALL_FUNCS):
        if fno in highlight_funcs:
            tick.set_fontweight("bold")
            tick.set_color("#004488")

    # Right-side class labels on second panel
    for cname, ymid in class_spans:
        axes[1].text(
            3.68, ymid, cname, ha="left", va="center", rotation=90,
            fontsize=8.5, fontweight="bold", color="#334E68",
        )

    # Shared colorbar at bottom
    fig.subplots_adjust(left=0.10, right=0.88, top=0.92, bottom=0.08, wspace=0.12)
    cbar_ax = fig.add_axes([0.16, 0.035, 0.66, 0.018])
    cbar = fig.colorbar(im, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Late-Stage Island Share (%, mean over final 20% of epochs)", fontsize=8.8)

    save_all_formats(fig, outdir, "fig4_final_shares")


def main():
    parser = argparse.ArgumentParser(description="Generate Figures 1-4 for AHIM paper")
    parser.add_argument("--results", type=str, default="results", help="Path to results/ directory containing D50 and D100")
    parser.add_argument("--outdir", type=str, default="figures", help="Output directory for generated figures")
    args = parser.parse_args()

    setup_matplotlib()
    make_fig1(args.outdir)
    make_fig2(args.results, args.outdir)
    make_fig3(args.results, args.outdir)
    make_fig4(args.results, args.outdir)


if __name__ == "__main__":
    main()
