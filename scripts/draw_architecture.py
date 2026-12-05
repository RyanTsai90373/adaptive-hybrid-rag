"""Render the planned project architecture for the report."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

fig, ax = plt.subplots(figsize=(12, 4.8), layout="constrained")
ax.set(xlim=(0, 12.3), ylim=(0, 5))
ax.axis("off")
nodes = {
    "corpus": (0.3, 3.4, "Documents\nQASPER / SciFact"),
    "chunk": (2.3, 3.4, "Parse and\nchunk"),
    "bm25": (4.3, 4.05, "BM25\nretrieval"),
    "dense": (4.3, 2.75, "Dense\nretrieval"),
    "query": (2.3, 1.1, "Query"),
    "rrf": (6.4, 3.4, "RRF\nfusion"),
    "policy": (8.4, 3.4, "Adaptive policy /\nreranking"),
    "generation": (10.35, 3.4, "Answer +\nprovenance"),
    "eval": (8.4, 1.1, "Retrieval and\nQA evaluation"),
    "gold": (10.35, 1.1, "Gold evidence\nand answers"),
}
for name, (x, y, label) in nodes.items():
    box = FancyBboxPatch((x, y), 1.6, .8, boxstyle="round,pad=0.1", facecolor="#e8f1fa", edgecolor="#27547c")
    ax.add_patch(box)
    ax.text(x+.8, y+.4, label, ha="center", va="center", fontsize=9)
def link(a, b):
    x,y,_=nodes[a]; u,v,_=nodes[b]
    ax.add_patch(FancyArrowPatch((x+1.65,y+.4),(u-.05,v+.4), arrowstyle="-|>", mutation_scale=12, color="#40566c"))
for a,b in [("corpus","chunk"),("chunk","bm25"),("chunk","dense"),("query","bm25"),("query","dense"),("bm25","rrf"),("dense","rrf"),("rrf","policy"),("policy","generation")]: link(a,b)
ax.annotate("", xy=(9.2,1.95), xytext=(9.2,3.3), arrowprops={"arrowstyle":"->", "color":"#40566c"})
ax.annotate("", xy=(9.8,1.95), xytext=(11.15,3.3), arrowprops={"arrowstyle":"->", "color":"#40566c"})
ax.annotate("", xy=(10.25,1.5), xytext=(10.0,1.5), arrowprops={"arrowstyle":"<-", "color":"#40566c"})
out = Path(__file__).resolve().parents[1] / "docs"
fig.savefig(out / "architecture.pdf", bbox_inches="tight")
fig.savefig(out / "architecture.png", dpi=200, bbox_inches="tight")
