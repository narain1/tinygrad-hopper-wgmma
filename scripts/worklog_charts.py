"""Draw the worklog charts for the blog from results/worklog, results/climb_shapes and the SASS dumps.

  python scripts/worklog_charts.py OUT_DIR        needs matplotlib
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import ncu_table as T  # noqa: E402

plt.rcParams.update({"svg.fonttype": "none", "font.family": "sans-serif", "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREY, RED, ORANGE = "#3b82f6", "#9ca3af", "#ef4444", "#f59e0b"


def pct(path: Path) -> dict[str, float]:
  text = path.read_text(); t, lab = T.parse(text), T.labels(text)
  cub = sum(us for name, us in t.items() if not name.startswith("hopper_"))
  return {lab[name]: cub / us * 100 for name, us in t.items() if name.startswith("hopper_") and name in lab}


def main(out: Path) -> None:
  out.mkdir(parents=True, exist_ok=True)
  steps = [("w0_hilbert", "0. hilbert"), ("w1_csn128", "1. staging\n128 wide"), ("w2_stages4", "2. 4 stages"),
           ("w3a_ku4_s3", "control:\nunroll, 3 st."), ("w3_ku4", "3. unroll 4"), ("w4_peel", "4. peel k=0"),
           ("w5_prodnest", "5. nested\nproducer")]
  p4, p8 = pct(Path("results/worklog/climb-4096.txt")), pct(Path("results/worklog/climb-8192.txt"))
  fig, ax = plt.subplots(figsize=(10.5, 4.4)); w = 0.38; x = range(len(steps))
  colors = [GREY if k.startswith("w3a") else BLUE for k, _ in steps]
  b1 = ax.bar([i - w / 2 for i in x], [p4[k] for k, _ in steps], w, color=colors, label="N=4096")
  b2 = ax.bar([i + w / 2 for i in x], [p8[k] for k, _ in steps], w, color=colors, alpha=0.55, label="N=8192")
  for bs in (b1, b2):
    for b in bs: ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15, f"{b.get_height():.1f}", ha="center", fontsize=9)
  ax.axhline(100, color=RED, ls="--", lw=1.2); ax.text(len(steps) - 0.6, 100.2, "cuBLAS", color=RED)
  ax.set_xticks(list(x)); ax.set_xticklabels([n for _, n in steps], fontsize=10)
  ax.set_ylim(96, 104); ax.set_ylabel("% of cuBLAS (H200, same container)")
  ax.set_title("Worklog steps (left bar N=4096, right bar N=8192)", loc="left")
  fig.tight_layout(); fig.savefig(out / "worklog.svg"); plt.close(fig)

  shapes = ["512", "1024", "1536", "2048", "64x8192x8192", "128x4096x4096", "256x8192x4096", "512x14336x4096",
            "4096x256x8192", "4096x4096x256", "4096", "8192"]
  rows = [(s, pct(Path(f"results/climb_shapes/climb-{s}.txt"))) for s in shapes]
  fig, ax = plt.subplots(figsize=(11, 4.6)); x = range(len(rows))
  b1 = ax.bar([i - w / 2 for i in x], [r.get("hilbert", 0) for _, r in rows], w, color=GREY, label="hilbert (one fixed config)")
  b2 = ax.bar([i + w / 2 for i in x], [r["auto"] for _, r in rows], w, color=BLUE, label="auto_cfg (per shape)")
  for b in b2: ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}", ha="center", fontsize=9)
  for i, (_, r) in enumerate(rows):
    if "hilbert" not in r: ax.text(i - w / 2, 3, "n/a", ha="center", fontsize=8, rotation=90, color="#6b7280")
  ax.axhline(100, color=RED, ls="--", lw=1.2)
  ax.set_xticks(list(x)); ax.set_xticklabels([s.replace("x", "×") for s, _ in rows], rotation=35, ha="right", fontsize=10)
  ax.set_ylim(0, 135); ax.set_ylabel("% of cuBLAS (H200)"); ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=10)
  ax.set_title("Small and skinny shapes (M×N×K)", loc="left")
  fig.tight_layout(); fig.savefig(out / "shapes-auto.svg"); plt.close(fig)


if __name__ == "__main__":
  main(Path(sys.argv[1] if len(sys.argv) > 1 else "results/charts"))
