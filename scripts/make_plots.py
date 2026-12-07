#!/usr/bin/env python3
"""Generate the vector (PDF) plots used in the OpenVLA review.

Every number below is copied verbatim from a primary source; the source table is
given next to each data block. No value is simulated or interpolated.
Run from the project root:  python3 scripts/make_plots.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures")
os.makedirs(OUT, exist_ok=True)

# Validated categorical palette (dataviz reference slots 1-3) + neutral grey.
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
INK, INK2 = "#191919", "#555555"
HATCH = {BLUE: "", ORANGE: "////", AQUA: "....", GREY: ""}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 8,
    "axes.labelsize": 7.5, "legend.fontsize": 6.8, "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK,
    "hatch.linewidth": 0.5, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})


def style(ax, ygrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if ygrid:
        ax.yaxis.grid(True, color="#e3e3e3", lw=0.5)
        ax.set_axisbelow(True)


def bar(ax, x, h, w, color, err=None, label=None):
    return ax.bar(x, h, w, color=color, edgecolor="white", linewidth=0.8,
                  hatch=HATCH.get(color, ""), yerr=err, label=label,
                  error_kw=dict(ecolor=INK2, elinewidth=0.6, capsize=1.6, capthick=0.6))


def save(fig, name):
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------------------
# 1. Ablation (Kim et al. 2024, Table 9; 8 BridgeData V2 tasks, 80 rollouts each)
# ---------------------------------------------------------------------------
tasks9 = ["Eggplant→pot (easy)", "Eggplant→pot", "Cup→sink", "Lift eggplant",
          "Carrot→plate", "Lift AAA battery", "Grapes out of pot", "{Eggplant,bottle}→pot"]
full = [10, 10, 7, 7.5, 8, 7, 4, 7.5]          # OpenVLA (OpenX mixture, DINOv2+SigLIP)
bridge = [8, 2, 4, 5.5, 4, 2, 3, 8]            # OpenVLA-Bridge (Bridge only, DINOv2+SigLIP)
siglip = [8, 3, 2, 6.5, 1, 2, 3, 7]            # OpenVLA-Bridge-SigLIP (Bridge only, SigLIP)
means = [40.6, 45.6, 76.3]; ses = [5.5, 5.6, 4.8]   # reported in Table 9
assert abs(np.mean(full) * 10 - 76.25) < 1e-6 and abs(np.mean(bridge) * 10 - 45.625) < 1e-6

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.05), gridspec_kw=dict(width_ratios=[1.25, 1.5]))
labels = ["SigLIP\nBridge only", "DINOv2+\nSigLIP\nBridge only", "DINOv2+\nSigLIP\nOpenX (=OpenVLA)"]
cols = [GREY, ORANGE, BLUE]
for i, (m, s, c) in enumerate(zip(means, ses, cols)):
    bar(a1, i, m, 0.62, c, err=s)
    a1.text(i, m + s + 2, f"{m:.1f}", ha="center", va="bottom", color=INK, fontsize=7)
a1.text(0.5, 58, "+5.0 pp\n(fusion)", ha="center", fontsize=6.3, color=INK)
a1.text(1.15, 90, "+30.7 pp (robot data)", ha="center", fontsize=6.3, color=INK)
a1.set_xticks(range(3)); a1.set_xticklabels(labels, fontsize=6.0)
a1.set_ylim(0, 105); a1.set_ylabel("Success rate (%) ± SE")
a1.set_title("(a) Mean over 8 tasks (10 trials/task)", loc="left")
style(a1)

y = np.arange(len(tasks9))
d_fusion = np.array(bridge) - np.array(siglip)
d_data = np.array(full) - np.array(bridge)
a2.axvline(0, color=INK2, lw=0.6)
a2.scatter(d_fusion, y + 0.14, s=16, color=ORANGE, marker="s", label="Adding DINOv2 (Bridge-only models)", zorder=3, edgecolor="white", linewidth=0.5)
a2.scatter(d_data, y - 0.14, s=18, color=BLUE, marker="o", label="Adding OpenX data (fused encoder)", zorder=3, edgecolor="white", linewidth=0.5)
a2.set_yticks(y); a2.set_yticklabels(tasks9, fontsize=6.3); a2.invert_yaxis()
a2.set_xlabel("Paired difference in successes per task (out of 10)")
a2.set_xlim(-2.5, 9)
a2.set_title("(b) Per-task paired effect of each component", loc="left")
a2.legend(loc="upper center", bbox_to_anchor=(0.42, -0.30), ncol=2, frameon=False, handletextpad=0.3)
a2.xaxis.grid(True, color="#e3e3e3", lw=0.5); a2.set_axisbelow(True)
for s in ("top", "right"):
    a2.spines[s].set_visible(False)
fig.tight_layout(w_pad=1.2)
save(fig, "plot_ablation.pdf")

# ---------------------------------------------------------------------------
# 2. Quantisation: non-blocking (Table 2/5) vs blocking control (Table 11)
# ---------------------------------------------------------------------------
prec = ["bfloat16", "int8", "int4"]
nonblock = [71.3, 58.1, 71.9]; nonblock_se = [4.8, 5.1, 4.7]
block = [70.0, 74.4, 68.8]; block_se = [5.1, 4.9, 5.2]
fig, ax = plt.subplots(figsize=(3.45, 1.95))
x = np.arange(3); w = 0.36
bar(ax, x - w / 2, nonblock, w, BLUE, err=nonblock_se, label="Non-blocking control (Table 2)")
bar(ax, x + w / 2, block, w, ORANGE, err=block_se, label="Blocking control (Table 11)")
for xi, v, s in zip(x - w / 2, nonblock, nonblock_se):
    ax.text(xi, v + s + 1.5, f"{v:.1f}", ha="center", fontsize=6.3, color=INK)
for xi, v, s in zip(x + w / 2, block, block_se):
    ax.text(xi, v + s + 1.5, f"{v:.1f}", ha="center", fontsize=6.3, color=INK)
ax.set_xticks(x); ax.set_xticklabels(["bfloat16", "int8\n(1.2 Hz on A5000)", "int4\n(3 Hz on A5000)"]); ax.set_ylim(0, 100)
ax.set_ylabel("Success rate (%) ± SE")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=2, frameon=False, fontsize=6.2, columnspacing=0.8)
style(ax)
save(fig, "plot_quantization.pdf")

# ---------------------------------------------------------------------------
# 3. Parameter-efficient fine-tuning trade-off (Table 1; 33 rollouts/method)
# ---------------------------------------------------------------------------
strat = ["Full FT", "Last layer", "Frozen vision", "Sandwich", "LoRA r=32", "LoRA r=64"]
succ = [69.7, 30.3, 47.0, 62.1, 68.2, 68.2]; se = [7.2, 6.1, 6.9, 7.9, 7.5, 7.8]
params = [7188.1, 465.1, 6760.4, 914.2, 97.6, 195.2]; vram = [163.3, 51.4, 156.2, 64.0, 59.7, 60.5]
fig, (b1, b2) = plt.subplots(1, 2, figsize=(7.0, 1.9), sharey=True)
off = {"Full FT": (6, -2), "Last layer": (5, -3), "Frozen vision": (-8, -11), "Sandwich": (5, -9),
       "LoRA r=32": (0, -19, "center"), "LoRA r=64": (5, -10)}
off2 = {"Full FT": (-30, 6), "Last layer": (5, -3), "Frozen vision": (-14, -12), "Sandwich": (6, -7),
        "LoRA r=32": (-6, -2, "right"), "LoRA r=64": None}   # r=32/64 overlap at ~60 GB: one shared label
for ax_, xs, oo in ((b1, params, off), (b2, vram, off2)):
    for n, xv, yv, e in zip(strat, xs, succ, se):
        c = BLUE if n.startswith("LoRA") else (ORANGE if n == "Full FT" else GREY)
        ax_.errorbar(xv, yv, yerr=e, fmt="o", ms=4.5, color=c, mec="white", mew=0.6,
                     ecolor=INK2, elinewidth=0.6, capsize=1.6)
        if oo[n] is None:
            continue
        lab = "LoRA r=32/64" if (ax_ is b2 and n == "LoRA r=32") else n
        dx, dy, *ha = oo[n]
        ax_.annotate(lab, (xv, yv), textcoords="offset points", xytext=(dx, dy), fontsize=6.2, color=INK,
                     ha=(ha[0] if ha else "left"))
    style(ax_); ax_.xaxis.grid(True, color="#e3e3e3", lw=0.5)
b1.set_xscale("log"); b1.set_xlabel("Trainable parameters (millions, log scale)")
b2.set_xlabel("Training GPU memory at batch 16 (GB)"); b2.set_xlim(22, 172)
b1.set_ylabel("Success (%) ± SE"); b1.set_ylim(15, 85)
b1.set_title("(a) Success vs. trainable parameters", loc="left")
b2.set_title("(b) Success vs. training memory", loc="left")
fig.tight_layout(w_pad=1.0)
save(fig, "plot_peft.pdf")

# ---------------------------------------------------------------------------
# 4. OpenVLA-OFT on LIBERO (Kim, Finn & Liang 2025, Tables I and II)
# ---------------------------------------------------------------------------
suites = ["Spatial", "Object", "Goal", "Long", "Average"]
ovla = [84.7, 88.4, 79.2, 53.7, 76.5]
pdac = [91.3, 92.7, 90.5, 86.5, 90.2]
oft = [96.2, 98.3, 96.2, 90.7, 95.3]
oftx = [97.6, 98.4, 97.9, 94.5, 97.1]
fig, (c1, c2) = plt.subplots(1, 2, figsize=(7.0, 2.0), gridspec_kw=dict(width_ratios=[2.1, 1]))
x = np.arange(5); w = 0.2
series = [(ovla, GREY, "OpenVLA (AR, 1 action)"), (pdac, BLUE, "+ parallel decoding & chunk (K=8)"),
          (oft, ORANGE, "+ continuous L1 (= OFT)"), (oftx, AQUA, "OFT + wrist cam. & proprio.")]
for k, (vals, c, lab) in enumerate(series):
    bar(c1, x + (k - 1.5) * w, vals, w, c, label=lab)
for k, vals in ((0, ovla), (3, oftx)):
    c1.text(4 + (k - 1.5) * w, vals[4] + 1.2, f"{vals[4]:.1f}", ha="center", fontsize=6.0, color=INK)
c1.text(3 - 1.5 * w, ovla[3] + 1.2, "53.7", ha="center", fontsize=6.0, color=INK)
c1.set_xticks(x); c1.set_xticklabels(suites); c1.set_ylim(40, 104); c1.set_ylabel("LIBERO success (%)")
c1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.30), ncol=2, frameon=False, fontsize=6.2, columnspacing=0.8)
style(c1)
variants = ["AR\nbase", "PD", "PD\n+AC", "PD+AC\n+L1", "+wrist\n+proprio"]
thr = [4.2, 15.9, 108.8, 109.7, 71.4]
cc = [GREY, GREY, BLUE, ORANGE, AQUA]
for i, (v, c) in enumerate(zip(thr, cc)):
    bar(c2, i, v, 0.62, c)
    c2.text(i, v + 2, f"{v:g}", ha="center", fontsize=6.0, color=INK)
c2.set_xticks(range(5)); c2.set_xticklabels(variants, fontsize=5.8)
c2.set_ylabel("Actions per second (A100)"); c2.set_ylim(0, 125)
c2.set_title("Throughput (Table II)", loc="left", fontsize=7)
style(c2)
fig.tight_layout(w_pad=1.0)
save(fig, "plot_oft.pdf")

# ---------------------------------------------------------------------------
# 5. LIBERO-Plus robustness (Fei et al. 2025, main robustness table)
# ---------------------------------------------------------------------------
pert = ["Original", "Camera", "Robot init.", "Language", "Light", "Background", "Noise", "Layout"]
lp_ovla = [76.5, 1.1, 4.1, 26.8, 4.4, 25.3, 19.3, 31.6]
lp_oft = [97.1, 59.7, 37.2, 81.5, 85.8, 92.4, 76.7, 77.1]
lp_pi0 = [94.2, 15.8, 6.6, 61.0, 79.6, 78.5, 79.4, 70.4]
fig, ax = plt.subplots(figsize=(7.0, 1.85))
x = np.arange(len(pert)); w = 0.26
bar(ax, x - w, lp_ovla, w, BLUE, label="OpenVLA")
bar(ax, x, lp_oft, w, ORANGE, label="OpenVLA-OFT")
bar(ax, x + w, lp_pi0, w, AQUA, label=r"$\pi_0$")
for xi, v in zip(x - w, lp_ovla):
    ax.text(xi, v + 1.5, f"{v:.1f}", ha="center", fontsize=5.8, color=INK)
ax.axvline(0.5, color="#cfcfcf", lw=0.6, ls="--")
ax.set_xticks(x); ax.set_xticklabels(pert); ax.set_ylim(0, 105)
ax.set_ylabel("LIBERO success (%)")
ax.legend(loc="upper right", ncol=3, frameon=False)
style(ax)
save(fig, "plot_liberoplus.pdf")

# ---------------------------------------------------------------------------
# 6. Training mixture (Kim et al. 2024, Table 3)
# ---------------------------------------------------------------------------
mix = {"Bridge": 13.3, "Fractal (RT-1)": 12.7, "Kuka": 12.7, "DROID*": 10.0, "BC-Z": 7.5,
       "FMB": 7.1, "Language Table": 4.4, "Stanford Hydra": 4.4, "Taco Play": 3.0,
       "Furniture Bench": 2.4, "Roboturk": 2.3, "Austin Sailor": 2.2, "UTAustin Mutex": 2.2}
# Remaining 14 datasets as listed in Table 3 (two entries are "<0.1%", counted as 0 here).
rest = [0.4, 0.2, 0.9, 1.2, 2.0, 0.2, 0.8, 0.0, 1.7, 0.0, 0.9, 0.7, 0.2, 1.4]
other = sum(rest)   # = 10.6 %; NB: published weights sum to ~94.8 %, not 100 %
names = list(mix) + ["14 other datasets (sum)"]
vals = list(mix.values()) + [other]
fig, ax = plt.subplots(figsize=(3.45, 2.45))
yy = np.arange(len(names))
ax.barh(yy, vals, 0.68, color=[BLUE] * len(mix) + [GREY], edgecolor="white", linewidth=0.8)
for yi, v in zip(yy, vals):
    ax.text(v + 0.3, yi, f"{v:.1f}%", va="center", fontsize=6.0, color=INK)
ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=6.4); ax.invert_yaxis()
ax.set_xlabel("Sampling weight in the training mixture (%)"); ax.set_xlim(0, 16.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.xaxis.grid(True, color="#e3e3e3", lw=0.5); ax.set_axisbelow(True)
save(fig, "plot_mixture.pdf")
print("other =", round(other, 1), "total listed =", round(sum(mix.values()) + other, 1))
