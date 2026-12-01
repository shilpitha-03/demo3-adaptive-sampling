"""Plot training curves from DEMO3/TD-MPC2 console logs (no wandb needed).

Usage (inside WSL):
  /root/envs/demo3/bin/python scripts/plot_progress.py /root/demo3-runs/expert-mw-assembly.log
  /root/envs/demo3/bin/python scripts/plot_progress.py LOG [LOG ...] --out plot.png --watch 60

Parses lines such as
  " train  E: 16  I: 1,280  R: 0.0  MAX_R: 0.0  S: 0.0  T: 0:01:13"
and writes a PNG with episode reward, max per-step reward and success rate vs. env steps.
Note: when stdout goes to a file, Python buffers it, so a running log updates in ~8 KB chunks.
"""
import argparse
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LINE = re.compile(r"^\s*(train|eval|pretrain)\s+(.*)$")
FIELD = re.compile(r"([A-Z_]+):\s+([0-9:.,\-e]+)")


def parse(path):
    data = {}
    text = Path(path).read_text(errors="ignore").replace("\r", "\n")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)  # strip colour codes
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        kind, rest = m.groups()
        f = {k: v.replace(",", "") for k, v in FIELD.findall(rest)}
        if "I" not in f:
            continue
        rows = data.setdefault(kind, {"I": [], "R": [], "MAX_R": [], "S": []})
        for k in rows:
            try:
                rows[k].append(float(f.get(k, "nan")))
            except ValueError:
                rows[k].append(float("nan"))
    return data


def plot(paths, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    titles = [("R", "Episode reward"), ("MAX_R", "Max per-step reward (stage)"), ("S", "Success rate")]
    for path in paths:
        name = Path(path).stem
        data = parse(path)
        for ax, (key, title) in zip(axes, titles):
            for kind, style in (("train", dict(alpha=0.45, lw=1)), ("eval", dict(marker="o", ms=3, lw=1.8))):
                rows = data.get(kind)
                if rows and rows["I"]:
                    ax.plot(rows["I"], rows[key], label=f"{name} {kind}", **style)
            ax.set_title(title)
            ax.set_xlabel("environment steps")
            ax.grid(alpha=0.3)
    axes[2].set_ylim(-0.05, 1.05)
    axes[0].legend(fontsize=8)
    last = {k: v["I"][-1] for k, v in parse(paths[-1]).items() if v["I"]}
    fig.suptitle(f"Training progress — last logged step: {int(max(last.values(), default=0)):,}  ({time.strftime('%H:%M:%S')})")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"wrote {out}  (last step {int(max(last.values(), default=0)):,})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "progress.png"))
    ap.add_argument("--watch", type=int, default=0, help="re-plot every N seconds")
    a = ap.parse_args()
    while True:
        plot(a.logs, a.out)
        if not a.watch:
            break
        time.sleep(a.watch)
