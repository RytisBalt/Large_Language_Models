"""Draw the RAG retrieval comparison to results/system_diagram.png."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


fig, ax = plt.subplots(figsize=(12, 5))
ax.set_xlim(0, 12)
ax.set_ylim(0, 5)
ax.axis("off")

COLORS = {
    "data": "#dbe9f6",
    "retrieval": "#fff2cc",
    "generation": "#f8d7da",
    "evaluation": "#e8e0f0",
}


def box(x, y, width, height, label, color):
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.15,rounding_size=0.12",
        facecolor=COLORS[color], edgecolor="#444", linewidth=1.2,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=9)


def arrow(x1, y1, x2, y2):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops={"arrowstyle": "-|>", "color": "#333", "lw": 1.3},
    )


box(0.3, 3.2, 2.0, 1.0, "Source documents", "data")
box(2.9, 3.2, 2.0, 1.0, "Clean and chunk\ningest.py", "data")
box(5.4, 3.2, 2.3, 1.0, "Dense / BM25\nindexes", "data")
box(8.2, 3.2, 1.8, 1.0, "Top-5 dense, BM25,\nor hybrid (RRF)", "retrieval")
box(10.3, 3.2, 1.4, 1.0, "Question", "data")
arrow(2.3, 3.7, 2.9, 3.7)
arrow(4.9, 3.7, 5.4, 3.7)
arrow(7.7, 3.7, 8.2, 3.7)

box(7.9, 1.0, 1.9, 1.0, "Retrieved chunks", "retrieval")
box(4.8, 1.0, 2.2, 1.0, "Qwen answer with\nsource citations", "generation")
box(1.4, 1.0, 2.4, 1.0, "Saved per-question\nevaluation output", "evaluation")
arrow(11.0, 3.2, 9.0, 2.0)
arrow(8.8, 3.2, 8.8, 2.0)
arrow(7.9, 1.5, 7.0, 1.5)
arrow(4.8, 1.5, 3.8, 1.5)

ax.set_title("RAG retrieval comparison", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig("results/system_diagram.png", dpi=200)
print("saved results/system_diagram.png")
