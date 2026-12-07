"""
Collect the 200-episode checkpoint tests (tools/eval_checkpoint.py outputs) into results/test200.csv.
Usage: python analysis/presentation/collect_test200.py ARM:SEED:MACHINE=RUN_DIR ...
Each RUN_DIR holds test200/test200_agent_300000.json. All runs must share the same layout hash.
"""
import json
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
rows = []
for spec in sys.argv[1:]:
    tag, d = spec.split("=", 1)
    arm, seed, machine = tag.split(":")
    j = Path(d) / "test200" / "test200_agent_300000.json"
    if not j.exists():
        print("missing", j); continue
    s = json.loads(j.read_text())
    rows.append(dict(arm=arm, seed=int(seed), machine=machine, n_episodes=s["n_episodes"], n_success=s["n_success"],
                     success=s["success"], wilson_lo=s["success_wilson95"][0], wilson_hi=s["success_wilson95"][1],
                     reached_stage1=s["reached_stage_ge"]["1"], reached_stage2=s["reached_stage_ge"]["2"],
                     reached_stage3=s["reached_stage_ge"]["3"], layout_sha256=s["layout_sha256"],
                     layouts_identical_on_re_reset=s["layouts_identical_on_re_reset"],
                     eval_code_commit=s["code_commit"], tested_on="RTX 5070 Laptop (shilpitha)"))
df = pd.DataFrame(rows).sort_values(["arm", "seed"])
assert df.layout_sha256.nunique() == 1, "runs were tested on different layouts"
assert df.layouts_identical_on_re_reset.all()
df.to_csv(REPO / "results" / "test200.csv", index=False, float_format="%.4f")
print(df[["arm", "seed", "machine", "n_success", "success"]].to_string(index=False))
