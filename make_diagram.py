"""Draw the exam RAG pipeline to results/exam_system_diagram.png."""

from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle


COLORS = {
    "index": "#e4efd8",
    "retrieval": "#fff2cc",
    "generation": "#f8d7da",
    "evaluation": "#e8e0f0",
}
EDGE = "#444444"


def box(ax, x, y, width, height, label, color):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=COLORS[color], edgecolor=EDGE, linewidth=1.2,
        )
    )
    ax.text(
        x + width / 2, y + height / 2, label,
        ha="center", va="center", fontsize=10, linespacing=1.2,
    )


def arrow(ax, *points):
    if len(points) > 2:
        x, y = zip(*points[:-1])
        ax.plot(x, y, color=EDGE, linewidth=1.2, solid_joinstyle="round")
    ax.annotate(
        "", xy=points[-1], xytext=points[-2],
        arrowprops={
            "arrowstyle": "-|>", "color": EDGE, "linewidth": 1.2,
            "shrinkA": 0, "shrinkB": 0,
        },
    )


def draw_conditions(ax):
    conditions = (
        (1.55, "dense (baseline)", 5, "3B"),
        (3.93, "dense-rerank", 5, "3B"),
        (6.31, "dense-rerank-k3", 3, "3B"),
        (8.69, "dense-rerank-7b", 5, "7B (4-bit)"),
        (11.07, "dense-rerank-k3-7b", 3, "7B (4-bit)"),
        (13.45, "hybrid-prefix5-rerank", 5, "3B"),
    )
    for x, condition, k, model in conditions:
        box(ax, x - 1.15, 4.30, 2.30, 0.78, f"{condition}\n{k} chunks, {model}", "retrieval")
        arrow(ax, (x, 4.30), (x, 3.90))

    arrow(ax, (1.55, 6.04), (1.55, 5.08))
    ax.plot((8.69, 8.69), (6.04, 5.53), color=EDGE, linewidth=1.2)
    ax.hlines(5.53, conditions[1][0], conditions[-1][0], color=EDGE, linewidth=1.2)
    for x, *_ in conditions[1:]:
        arrow(ax, (x, 5.53), (x, 5.08))


def main():
    fig = Figure(figsize=(15, 10))
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0.025, 0.025, 0.95, 0.95), xlim=(0, 15), ylim=(0, 10))
    ax.set_axis_off()
    ax.text(
        7.50, 9.73, "Knowledge assistant: Lithuanian retrieval and reranking",
        ha="center", va="center", fontsize=16, weight="bold",
    )

    box(
        ax, 4.57, 8.62, 5.86, 0.76,
        "Midterm index\n2,094 chunks (chunks.jsonl) and bge-m3 embeddings", "index",
    )
    box(ax, 0.40, 7.41, 2.30, 0.74, "Question", "generation")
    box(
        ax, 4.57, 7.41, 5.86, 0.74,
        "First-stage retrieval (retrieve.py)\nDense or hybrid-prefix5 (dense + BM25, fused by RRF)",
        "retrieval",
    )
    arrow(ax, (7.50, 8.62), (7.50, 8.15))
    arrow(ax, (2.70, 7.78), (4.57, 7.78))

    ax.add_patch(
        Rectangle((0.23, 4.14), 14.54, 2.98, fill=False,
                  edgecolor="#b8860b", linestyle="--", linewidth=1.2)
    )
    ax.text(14.55, 6.89, "Experiment conditions", ha="right", va="center",
            fontsize=10, weight="bold", color="#806000")
    box(ax, 0.40, 6.04, 2.30, 0.82, "Midterm baseline\nTop 5 dense chunks", "retrieval")
    box(
        ax, 6.24, 6.04, 4.90, 0.82,
        "Top 20 chunks from dense or hybrid-prefix5\nRerank with bge-reranker-v2-m3",
        "retrieval",
    )
    arrow(ax, (7.50, 7.41), (7.50, 7.00), (1.55, 7.00), (1.55, 6.86))
    arrow(ax, (7.50, 7.00), (8.69, 7.00), (8.69, 6.86))
    draw_conditions(ax)

    box(ax, 0.40, 3.22, 14.20, 0.68, "Top 3 or 5 retrieved chunks", "generation")
    box(
        ax, 0.40, 1.35, 4.35, 1.25,
        "answer.py\nLocal Qwen2.5 with numbered sources\nSame prompt for 3B and 7B",
        "generation",
    )
    box(
        ax, 5.20, 1.35, 4.40, 1.25,
        "Answer with citations\nor INSUFFICIENT EVIDENCE\nask.py / app.py",
        "generation",
    )
    box(
        ax, 10.05, 1.35, 4.55, 1.25,
        "evaluate.py\nHit, recall and MRR at k\nString checks, refusals, tokens and latency",
        "evaluation",
    )
    box(ax, 10.05, 0.35, 4.55, 0.62, "results/\nSaved runs and comparison tables", "evaluation")
    arrow(ax, (2.575, 3.22), (2.575, 2.60))
    arrow(ax, (12.325, 3.22), (12.325, 2.60))
    arrow(ax, (4.75, 1.975), (5.20, 1.975))
    arrow(ax, (9.60, 1.975), (10.05, 1.975))
    arrow(ax, (12.325, 1.35), (12.325, 0.97))

    output = Path(__file__).resolve().parent / "results" / "exam_system_diagram.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=200)
    print("saved results/exam_system_diagram.png")


if __name__ == "__main__":
    main()
