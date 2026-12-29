"""Контроль длительности обучения: R и R+S с коротким (1 200 шагов) и длинным бюджетом.

Длинный бюджет подобран так, чтобы R+S прошёл столько же ЭПОХ, сколько R за 1 200 шагов;
R обучается с тем же длинным бюджетом, чтобы сравнение при равных шагах тоже было возможно.
python -m src.equal_epochs -> reports/runs_epochs/*.json, reports/results/equal_epochs*.csv (--compare — без обучения)
"""
import json
import sys

import numpy as np
import pandas as pd

from src import train
from src.results import OUT, boot_delta
from src.train import K, LABELS, ROOT

MAIN = ROOT / "reports" / "runs"
EP = ROOT / "reports" / "runs_epochs"


def main():
    if "--compare" not in sys.argv:
        train.RUNS = EP
        for task in ("text", "image"):
            for f in range(K):
                n = {v: json.loads((MAIN / f"{task}_main_{v}_{f}.json").read_text())["n_train"] for v in ("R", "R+S")}
                for v in ("R+S", "R"):
                    train.run(task, v, f, steps=round(1200 * n["R+S"] / n["R"] / 60) * 60)
    S, D, N = [], [], []
    for task in ("text", "image"):
        L = lambda d, v: {f: json.loads((d / f"{task}_main_{v}_{f}.json").read_text()) for f in range(K)}
        q = {"R1": L(MAIN, "R"), "S1": L(MAIN, "R+S"), "R2": L(EP, "R"), "S2": L(EP, "R+S")}
        for k, x in q.items():
            f1 = [x[f]["test"]["f1"] for f in x]
            S.append(dict(task=task, run=k, variant=x[0]["variant"], steps=x[0]["cfg"]["steps"], epochs=np.mean([x[f]["epochs"] for f in x]),
                          test_f1=np.mean(f1), test_sd=np.std(f1, ddof=1), cv_f1=np.mean([x[f]["fold"]["f1"] for f in x]),
                          val_loss=np.mean([x[f]["curve"][-1]["val_loss"] for f in x]), seconds=np.median([x[f]["seconds"] for f in x])))
        for a, b in (("R1", "S1"), ("R1", "S2"), ("R2", "S2"), ("S1", "S2"), ("R1", "R2")):
            for part in ("test", "manual"):
                D.append(dict(task=task, base=a, run=b, part=part, **dict(zip(("delta", "lo", "hi"), boot_delta(q[a], q[b], part, len(LABELS[task]))))))
            for i, z in enumerate(q[a][0]["noise"]):
                d = np.array([q[b][f]["noise"][i]["f1"] - q[a][f]["noise"][i]["f1"] for f in range(K)])
                N.append(dict(task=task, base=a, run=b, kind=z["kind"], level=z["level"], f1_base=np.mean([q[a][f]["noise"][i]["f1"] for f in range(K)]),
                              f1=np.mean([q[b][f]["noise"][i]["f1"] for f in range(K)]), delta=d.mean(), half=2.776 * d.std(ddof=1) / K**.5))
    for name, t in (("equal_epochs", S), ("equal_epochs_deltas", D), ("equal_epochs_noise", N)):
        t = pd.DataFrame(t)
        t.to_csv(OUT / f"{name}.csv", index=False)
        print(t.round(3).to_string())


if __name__ == "__main__":
    main()
