"""Generate SignSpeak results figures from reported aggregate metrics only."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("paper_figures")
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 160,
})


def label_bars(ax, bars, texts, dy=0.0):
    for bar, text in zip(bars, texts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + dy,
            text,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )


# Fig. 1 — cross-validation accuracy
fig, ax = plt.subplots(figsize=(6.2, 3.6))
labels = ["5-fold CV", "LOPO CV"]
vals = [52.73, 76.33]
bars = ax.bar(labels, vals, color=["#4C78A8", "#F58518"], width=0.55, zorder=3)
ax.set_ylim(0, 100)
ax.set_ylabel("Mean accuracy (%)")
ax.set_title("Cross-validation accuracy (20 ISL word classes)")
label_bars(ax, bars, ["52.73%", "76.33%"], dy=2)
fig.tight_layout()
fig.savefig(OUT / "fig1_cv_accuracy.png")
plt.close()

# Fig. 2 — runtime and footprint
# Latency bar is 0.40 s drawn in units of 0.1 s so it shares the axis.
fig, ax = plt.subplots(figsize=(6.6, 3.6))
metrics = ["Min FPS", "Max FPS", "Commit latency\n(0.1 s units)", "Model size (MB)"]
vals = [28, 35, 4.0, 4.5]
colors = ["#54A24B", "#88D27A", "#E45756", "#72B7B2"]
bars = ax.bar(metrics, vals, color=colors, width=0.62, zorder=3)
ax.set_ylim(0, 48)
ax.set_ylabel("Value")
ax.set_title("Runtime and footprint on Intel Core i5-12450H")
label_bars(ax, bars, ["28 FPS", "35 FPS", "0.35–0.45 s", "~4.5 MB"], dy=0.6)
fig.tight_layout()
fig.savefig(OUT / "fig2_runtime.png")
plt.close()

# Fig. 3 — hand usage in the 20-sign vocabulary
# 1-hand: food, water, not, thank_you, i_me
# 2-hand: help, how, school, nice, hurt, crying, do, take_care
# untagged: that, really, tell, old_age, go, angry, someone
fig, ax = plt.subplots(figsize=(6.2, 3.6))
cats = ["Tagged 1-hand", "Tagged 2-hand", "Hand count\nnot tagged"]
counts = [5, 8, 7]
bars = ax.bar(cats, counts, color=["#4C78A8", "#F58518", "#B279A2"], width=0.55, zorder=3)
ax.set_ylim(0, 12)
ax.set_ylabel("Number of signs (of 20)")
ax.set_title("Active vocabulary by hand usage")
label_bars(ax, bars, ["5", "8", "7"], dy=0.15)
fig.tight_layout()
fig.savefig(OUT / "fig3_vocab_hands.png")
plt.close()

# Fig. 4 — corpus and tests
fig, ax = plt.subplots(figsize=(6.4, 3.6))
stages = ["Curated\nsamples", "Classes", "LOPO signer\npartitions", "Pytest cases\npassing"]
vals = [277, 20, 61, 3]
colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
bars = ax.bar(stages, vals, color=colors, width=0.62, zorder=3)
ax.set_ylim(0, 340)
ax.set_ylabel("Count")
ax.set_title("Evaluation corpus and automated tests")
label_bars(ax, bars, ["277", "20", "61", "3"], dy=8)
fig.tight_layout()
fig.savefig(OUT / "fig4_corpus.png")
plt.close()

print("Wrote:", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))