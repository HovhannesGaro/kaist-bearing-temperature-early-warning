"""Compact IEEE-column figures for the conference version, drawn from the notebook's exported tables.
Usage: python3 make_figures.py <results_dir> <out_dir>
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

RES, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "legend.frameon": False, "lines.linewidth": 1.1,
})
C = {"V": "#2a78d6", "T": "#eb6834", "V+T": "#1baf7a", "T_raw": "#eb6834", "V+T_raw": "#1baf7a"}
INK, MUTED, GRID = "#222222", "#6b6f76", "#e4e4e4"
COL_W = 3.45

hourly = pd.read_csv(RES / "features_hourly.csv").sort_values("hour")
allset = pd.read_csv(RES / "step3_all_settings.csv")
h = hourly["hour"].to_numpy()


def stage_lines(ax, label=False, ymax=None):
    for x in (40, 100):
        ax.axvline(x, color=MUTED, lw=0.6, ls="--", zorder=0)
    if label:
        for x, t in ((20, "Healthy"), (70, "Developing"), (114, "Advanced")):
            ax.text(x, 1.02, t, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.3, color=MUTED)


# ---------------- Fig. 2: lifecycle
fig, axes = plt.subplots(2, 1, figsize=(COL_W, 2.55), sharex=True, gridspec_kw={"hspace": 0.18})
ax = axes[0]
ax.plot(h, hourly["vib_x_rms"], color=C["V"], label="X axis")
ax.plot(h, hourly["vib_y_rms"], color="#8fb8ea", label="Y axis")
ax.set_ylabel("Vibration RMS")
stage_lines(ax, label=True)
ax.legend(loc="upper left", ncol=2, handlelength=1.4)
i124 = int(np.argmax(hourly["vib_x_rms"].to_numpy()))
ax.annotate(f"jump at hour {h[i124]}", xy=(h[i124], hourly['vib_x_rms'].iloc[i124]), xytext=(70, 1.2),
            fontsize=6.2, color=INK, arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
ax = axes[1]
ax.plot(h, hourly["temp_bearing_rms"], color=C["T"], label="Bearing")
ax.plot(h, hourly["temp_ambient_rms"], color="#9a9da3", label="Ambient")
ax.set_ylabel("Temperature (°C)")
ax.set_xlabel("Hour of test")
stage_lines(ax)
ax.legend(loc="upper left", ncol=2, handlelength=1.4)
tb = hourly["temp_bearing_rms"].to_numpy()
ax.annotate("start-up transient", xy=(1, tb[1]), xytext=(6, 66), fontsize=6.2, arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
ax.annotate("+5.1 °C step", xy=(48, tb[48]), xytext=(52, 74), fontsize=6.2, arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
ax.set_xlim(0, 128)
for a in axes:
    a.grid(axis="y", color=GRID, lw=0.5)
fig.savefig(OUT / "fig_lifecycle.pdf", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

# ---------------- Fig. 3: warning timeline
order = ["V", "V+T_raw", "T_raw", "V+T", "T"]
names = {"V": "V", "V+T_raw": "V+T$_{raw}$", "T_raw": "T$_{raw}$", "V+T": "V+T", "T": "T"}
NONE_X = 136
fig, ax = plt.subplots(figsize=(COL_W, 2.05))
rng = np.random.default_rng(0)
for yi, fs in enumerate(order):
    d = allset[allset.feature_set == fs]
    w = d["warning_hour"].to_numpy().astype(float)
    xs = np.where(d["never_warned"].to_numpy(), NONE_X, w)
    y = -yi + rng.uniform(-0.17, 0.17, len(xs))
    hollow = fs.endswith("raw")
    ax.scatter(xs, y, s=11, facecolor="white" if hollow else C[fs], edgecolor=C[fs], linewidth=0.8, zorder=3)
    q1, med, q3 = np.percentile(w, [25, 50, 75])
    ax.plot([q1, q3], [-yi, -yi], color="#9a9da3", lw=4, alpha=0.45, solid_capstyle="butt", zorder=2)
    ax.plot([med, med], [-yi - 0.3, -yi + 0.3], color=INK, lw=1.2, zorder=4)
    ax.text(NONE_X + 9, -yi, f"{med:g}", va="center", ha="left", fontsize=6.3)
ax.text(NONE_X + 9, 0.62, "median", fontsize=6.0, color=MUTED, ha="left")
ax.set_yticks([-i for i in range(len(order))], [names[f] for f in order])
ax.axvline(48, color=MUTED, lw=0.6, ls=":")
ax.axvline(124, color=MUTED, lw=0.6, ls=":")
ax.axvspan(0, 38, color="#f1f2f4", zorder=0)
ax.text(19, 0.62, "reference healthy", ha="center", fontsize=6.0, color=MUTED)
ax.set_xticks([0, 20, 40, 60, 80, 100, 120, NONE_X], ["0", "20", "40", "60", "80", "100", "120", "none"])
ax.set_xlim(-2, NONE_X + 6)
ax.set_ylim(-len(order) + 0.45, 0.95)
ax.set_xlabel("First persistent warning (hour of test)")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
fig.savefig(OUT / "fig_timeline.pdf", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

# ---------------- Fig. 4: speed vs reliability
fig, ax = plt.subplots(figsize=(COL_W, 1.75))
pos = {"V": (6, 1), "V+T_raw": (6, 2), "T_raw": (6, -5), "V+T": (6, 5), "T": (4, -5)}
FA_END = 38  # false alarms are counted in hours N..37, i.e. 38 - N monitored healthy hours
for fs in order:
    d = allset[allset.feature_set == fs]
    med = d["warning_hour"].median()
    rate = 100 * (d["false_alarm_hours"] / (FA_END - d["N"])).mean()   # comparable across N
    hollow = fs.endswith("raw")
    ax.scatter(med, rate, s=30, facecolor="white" if hollow else C[fs], edgecolor=C[fs], linewidth=1.1, zorder=3)
    dx, dy = pos[fs]
    ax.annotate(f"{names[fs]}  (hour {med:g}, {rate:.1f}%)", (med, rate), xytext=(dx, dy), textcoords="offset points",
                fontsize=6.3, ha={"T": "right"}.get(fs, "left"), va="bottom" if dy > 0 else "top")
ax.set_xlabel("Median first warning hour (27 settings)")
ax.set_ylabel("Mean false-alarm rate\n(% of healthy hours)")
ax.set_xlim(40, 128)
ax.set_ylim(-3.5, 17)
ax.set_yticks([0, 5, 10, 15])
ax.grid(color=GRID, lw=0.5)
ax.text(41, -3.0, "← earlier", fontsize=6.0, color=MUTED)
fig.savefig(OUT / "fig_speed_reliability.pdf", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

# ---------------- Fig. 5: Delta-T rate over the healthy period
dT = hourly["delta_T"].to_numpy()
rate = np.diff(dT)  # rate[h-1] = dT[h] - dT[h-1], hours 1..128
hrs = np.arange(1, len(dT))
mask = hrs <= 39
ref = rate[(hrs >= 2) & (hrs <= 39)]
m, s = ref.mean(), ref.std(ddof=1)
z1 = (rate[0] - m) / s
fig, ax = plt.subplots(figsize=(COL_W, 1.45))
ax.bar(hrs[mask], rate[mask], width=0.75, color=np.where(hrs[mask] == 1, C["T"], "#b9bcc1"))
ax.axhspan(m - 3 * s, m + 3 * s, color="#e9eaec", zorder=0)
ax.axhline(0, color=INK, lw=0.5)
ax.annotate(f"hour 1: {rate[0]:.2f} °C/h ({abs(z1):.0f} SD below hours 2–39)", xy=(1.4, rate[0] * 0.9), xytext=(5, -7.5),
            fontsize=6.3, arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
ax.text(39.5, m + 3 * s + 0.25, "mean ± 3 SD of hours 2–39", fontsize=6.0, color=MUTED, ha="right", va="bottom")
ax.set_xlim(0, 40)
ax.set_xlabel("Hour of test (reference healthy period)")
ax.set_ylabel("ΔT rate (°C/h)")
fig.savefig(OUT / "fig_dt_rate.pdf", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print(f"dT rate hour1 {rate[0]:.2f}, mean {m:.3f}, sd {s:.3f}, z {z1:.1f}, max|2-39| {np.abs(ref).max():.2f}")
for fs in order:
    d = allset[allset.feature_set == fs]
    print(fs, d.warning_hour.median(), np.percentile(d.warning_hour, [25, 75]), int(d.never_warned.sum()), int((d.false_alarm_hours > 0).sum()))

# ---------------- Fig. 1: study design (full width)
fig = plt.figure(figsize=(7.1, 1.85))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 26)
ax.axis("off")


def box(x, y, w, hgt, title, body, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, hgt, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=0.7))
    ax.text(x + 0.8, y + hgt - 0.9, title, fontsize=6.8, fontweight="bold", va="top", color=INK)
    ax.text(x + 0.8, y + hgt - 3.6, body, fontsize=6.1, va="top", color=INK, linespacing=1.25)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=MUTED, mutation_scale=7))


grey, gec = "#f2f2f0", "#b9bab5"
blue, bec = "#e8f0fb", "#9bbbe6"
green, gnec = "#e6f5ee", "#93cfb1"
box(0.5, 6, 16.5, 14, "KAIST record", "1 NSK 6205 bearing,\n129 hourly files,\n25.6 kHz; X/Y vibration,\nbearing and ambient\ntemperature", grey, gec)
box(19.8, 6, 15.5, 14, "Features", "Per hour (Steps 1–2)\nPer 1-s window\n(Step 3)\nV 28 · T 14 · V+T 42\nT$_{raw}$ 12 · V+T$_{raw}$ 40", grey, gec)
box(38.6, 18, 29.5, 7.3, "Step 1 · reproduce [1]", "RF and SVM, stratified 5-fold CV", blue, bec)
box(38.6, 9.4, 29.5, 7.3, "Step 2 · time-blocked CV", "same models, 5 blocks, 2-h buffer", blue, bec)
box(38.6, 0.8, 29.5, 7.3, "Step 3 · past-only monitoring (new)", "baseline 0..N−1, 3 detectors, 27 settings", green, gnec)
box(71.5, 13.6, 27.8, 11.7, "Classification metrics", "fold and pooled accuracy,\nmacro-F1, ROC-AUC: how much\naccuracy depends on mixing\npast and future hours", blue, bec)
box(71.5, 0.8, 27.8, 11.0, "Warning metrics", "first persistent warning hour,\nfalse-alarm hours (N..37);\nrule: V+T earlier than V\nin ≥18 of 27 settings", green, gnec)
arrow(17.8, 13, 19.5, 13)
for yy in (21.6, 13.0, 4.4):
    arrow(36.1, 13, 38.3, yy)
arrow(68.9, 21.6, 71.2, 20.5)
arrow(68.9, 13.0, 71.2, 17.5)
arrow(68.9, 4.4, 71.2, 6.3)
fig.savefig(OUT / "fig_design.pdf", pad_inches=0.0)
plt.close(fig)
print("figures written to", OUT)
