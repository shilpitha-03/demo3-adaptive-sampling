"""Per-pod time cap for the demo3-* pods, called by cloud/watch_pods.sh on every check.

Rule (from the project owner):
  - every demo3-* pod has a cap of BASE_HOURS (4 h) after creation;
  - if a pod is training normally (no Traceback/FAIL in its log, step count increased within the
    last STALE_MIN minutes) and its projected finish is past its cap, the cap is extended to
    projected finish + 45 min, at most MAX_HOURS (6 h), as long as the balance still covers every
    running pod until its cap;
  - "ASK USER:" lines are printed if a pod would need more than MAX_HOURS, or if the balance does
    not cover all running pods until their caps (the cap is then not extended);
  - pods past their cap are deleted ("DELETE <id>" line; watch_pods.sh does the deletion).
Caps only ever grow; they are kept in a small JSON state file.
Speed = steps/s over the last ~15 min of "train" rows in the pod's container log (runpodctl pod logs).
"""
import datetime as dt
import json
import os
import re
import subprocess
import sys

BASE_HOURS = float(os.environ.get("MAX_HOURS", 4))
MAX_HOURS = float(os.environ.get("CAP_MAX_HOURS", 6))
MARGIN_H = 0.75
POST_H = 0.15          # results push + checkpoint upload + delete after training
STEPS = 300_000
STALE_MIN = 15
STATE = os.path.expanduser(os.environ.get("CAP_STATE", "~/.cache/demo3_pod_caps.json"))
RUNPODCTL = os.environ.get("RUNPODCTL", os.path.expanduser("~/.local/bin/runpodctl"))
TRAIN = re.compile(r"^\s*train\s+E:\s*[\d,]+\s+I:\s*([\d,]+)\s")


def utc(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00").replace(" UTC", "").replace(" +0000", "+00:00"))


def pod_progress(pid, now):
    """(healthy, reason, steps, rate steps/s) from the pod's recent container log."""
    try:
        out = subprocess.run([RUNPODCTL, "pod", "logs", pid, "--since", "40m", "--source", "container"],
                             capture_output=True, text=True, timeout=90).stdout
    except Exception as e:  # noqa: BLE001
        return False, f"log read failed: {e}", None, None
    rows, bad = [], None
    for line in out.splitlines():
        try:
            d = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        t = d.get("line", "")
        if "Traceback" in t or "FAIL" in t:
            bad = t.strip()[:120]
        m = TRAIN.match(t)
        if m and d.get("ts"):
            rows.append((utc(d["ts"]), int(m.group(1).replace(",", ""))))
    if bad:
        return False, f"error in log: {bad}", None, None
    if len(rows) < 2:
        return False, "not in online training yet (no train rows in the last 40 min)", None, None
    rows.sort()
    t1, s1 = rows[-1]
    if (now - t1).total_seconds() > STALE_MIN * 60:
        return False, f"no new train row for {(now - t1).total_seconds() / 60:.0f} min", s1, None
    old = [r for r in rows if (t1 - r[0]).total_seconds() >= 600] or rows[:1]
    t0, s0 = old[-1]
    if s1 <= s0 or t1 <= t0:
        return False, "steps not increasing", s1, None
    return True, "training", s1, (s1 - s0) / (t1 - t0).total_seconds()


def main():
    pods = [p for p in json.load(open(sys.argv[1])) if p.get("name", "").startswith("demo3-")]
    balance = float(sys.argv[2])
    now = dt.datetime.now(dt.timezone.utc)
    state = json.load(open(STATE)) if os.path.exists(STATE) else {}
    plan = []
    for p in pods:
        pid, created = p["id"], utc(p["createdAt"])
        age = (now - created).total_seconds() / 3600
        cap = max(BASE_HOURS, state.get(pid, BASE_HOURS))
        want, note = cap, ""
        healthy, reason, steps, rate = pod_progress(pid, now)
        if healthy:
            proj = age + (STEPS - steps) / rate / 3600 + POST_H
            note = f"{steps:,} steps, {rate:.1f} steps/s, projected done at {proj:.2f} h"
            if proj > cap:
                want = proj + MARGIN_H
                if want > MAX_HOURS:
                    print(f"ASK USER: {p['name']} ({pid}) projected to finish at {proj:.2f} h, "
                          f"needs a cap of {want:.2f} h > {MAX_HOURS:.0f} h max")
                    want = MAX_HOURS
        else:
            note = reason
        plan.append(dict(p=p, pid=pid, age=age, cap=cap, want=want, note=note))
    # balance must cover every running pod until its (new) cap
    need = sum(max(0.0, x["want"] - x["age"]) * float(x["p"].get("costPerHr") or 0) for x in plan)
    if need > balance:
        print(f"ASK USER: balance ${balance:.2f} < ${need:.2f} needed to run all pods to their caps; "
              f"caps not extended")
        for x in plan:
            x["want"] = x["cap"]
    for x in plan:
        if x["want"] > x["cap"] + 1e-6:
            print(f"   {x['p']['name']}: cap extended {x['cap']:.2f} h -> {x['want']:.2f} h")
        state[x["pid"]] = round(x["want"], 3)
        print(f"   {x['p']['name']} ({x['pid']}): age {x['age']:.2f} h, cap {x['want']:.2f} h, "
              f"${x['p'].get('costPerHr')}/h, {x['note']}")
        if x["age"] > x["want"]:
            print(f"DELETE {x['pid']} {x['p']['name']} past its cap ({x['age']:.2f} h > {x['want']:.2f} h)")
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump(state, open(STATE, "w"), indent=1)
    print(f"   balance ${balance:.2f}, needed to run all pods to their caps ${need:.2f}")


if __name__ == "__main__":
    main()
