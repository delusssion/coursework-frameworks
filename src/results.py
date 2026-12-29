"""Сводка экспериментов: python -m src.results -> reports/results/ (таблицы CSV и графики)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

from src.splits import ROOT, SEED
from src.train import LABELS, RUNS, VARIANTS

OUT = ROOT / "reports" / "results"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
COL = dict(zip(VARIANTS, ["#4C78A8", "#E45756", "#F2A93B", "#54A24B", "#9D6BB5", "#444444"]))


def load():
    # номер фолда — в имени файла: ключ "fold" внутри занят метриками на проверочном фолде
    return [dict(json.loads(p.read_text()), fold_id=int(p.stem.rsplit("_", 1)[1])) for p in sorted(RUNS.glob("*.json"))]


def ci(x):
    x = np.asarray(x)
    return stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def boot_delta(a, b, part, n_lab, reps=2000):
    """Парный бутстрэп прироста macro-F1 (b − a). Ресэмплируются объекты, разница усредняется по фолдам.
    test: один набор на все фолды; manual: объекты фолдов объединяются (каждый оценён один раз)."""
    rng, fs = np.random.default_rng(SEED), sorted(set(a) & set(b))

    def f1(y, p):                              # то же, что sklearn macro-F1, но через bincount — быстрее для бутстрэпа
        c = np.bincount(y * n_lab + p, minlength=n_lab**2).reshape(n_lab, n_lab)
        return np.mean(2 * np.diag(c) / np.maximum(c.sum(0) + c.sum(1), 1))
    if part == "manual":
        cat = lambda r, k: np.concatenate([r[f]["pred"][part][k] for f in fs])
        sets = [(cat(a, "y"), cat(a, "p"), cat(b, "p"))]
    else:
        sets = [tuple(np.array(x) for x in (a[f]["pred"][part]["y"], a[f]["pred"][part]["p"], b[f]["pred"][part]["p"])) for f in fs]
    d = lambda i: np.mean([f1(y[i], q[i]) - f1(y[i], p[i]) for y, p, q in sets])
    m = len(sets[0][0])
    s = [d(rng.integers(0, m, m)) for _ in range(reps)]
    return d(np.arange(m)), *np.percentile(s, [2.5, 97.5])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = {}
    for r in load():
        R.setdefault((r["task"], r["series"]), {}).setdefault(r["variant"], {})[r["fold_id"]] = r
    rows, deltas, noise = [], [], []
    for (task, series), vs in R.items():
        vs = {v: vs[v] for v in VARIANTS if v in vs}
        lab = LABELS[task]
        for v, fr in vs.items():
            rs = list(fr.values())
            g = lambda part, k="f1": np.array([r[part][k] for r in rs])
            ym, pm = (np.concatenate([r["pred"]["manual"][k] for r in rs]) for k in "yp")
            rows.append(dict(task=task, series=series, variant=v, folds=len(rs), n_train=np.mean([r["n_train"] for r in rs]),
                             epochs=np.mean([r["epochs"] for r in rs]), cv_f1=g("fold").mean(), cv_sd=g("fold").std(ddof=1) if len(rs) > 1 else np.nan,
                             cv_ci=ci(g("fold")), cv_acc=g("fold", "acc").mean(), test_f1=g("test").mean(),
                             test_sd=g("test").std(ddof=1) if len(rs) > 1 else np.nan, test_acc=g("test", "acc").mean(),
                             manual_f1=f1_score(ym, pm, average="macro", labels=range(len(lab)), zero_division=0), manual_acc=(ym == pm).mean(),
                             manual_n=len(ym), best_step=np.mean([r["best_step"] for r in rs]),
                             min_val_loss=np.mean([min(c["val_loss"] for c in r["curve"]) for r in rs]),
                             last_val_loss=np.mean([r["curve"][-1]["val_loss"] for r in rs]),
                             last_train_loss=np.mean([r["curve"][-1]["train_loss"] for r in rs]),
                             seconds=np.mean([r["seconds"] for r in rs]), rss_mb=np.mean([r["peak_rss_mb"] for r in rs]),
                             mps_mb=np.mean([r["peak_mps_mb"] for r in rs]),
                             **{f"f1_{l}": np.mean([r["test"]["f1_per_class"][i] for r in rs]) for i, l in enumerate(lab)}))
            for i, nz in enumerate(rs[0]["noise"]):
                f = np.mean([r["noise"][i]["f1"] for r in rs])
                noise.append(dict(task=task, series=series, variant=v, kind=nz["kind"], level=nz["level"], f1=f, drop=g("test").mean() - f))
            if v != "R" and "R" in vs:
                for part in ("test", "manual"):
                    deltas.append(dict(task=task, series=series, base="R", variant=v, part=part,
                                       **dict(zip(("delta", "lo", "hi"), boot_delta(vs["R"], fr, part, len(lab))))))
        if "R+H" in vs and "R+s" in vs:
            for part in ("test", "manual"):
                deltas.append(dict(task=task, series=series, base="R+s", variant="R+H", part=part,
                                   **dict(zip(("delta", "lo", "hi"), boot_delta(vs["R+s"], vs["R+H"], part, len(lab))))))
        # кривые
        fig, ax = plt.subplots(2, len(vs), figsize=(2.7 * len(vs) + .6, 5.2), sharey="row", squeeze=False)
        for j, (v, fr) in enumerate(vs.items()):
            C = [pd.DataFrame(r["curve"]).set_index("step") for r in fr.values()]
            M, S = pd.concat(C).groupby(level=0).mean(), pd.concat(C).groupby(level=0).std().fillna(0)
            for k, c, l in (("train_loss", "#4C78A8", "train"), ("val_loss", "#E45756", "validation")):
                ax[0, j].plot(M.index, M[k], color=c, label=l)
                ax[0, j].fill_between(M.index, M[k] - S[k], M[k] + S[k], color=c, alpha=.15, lw=0)
            for k, c, l in (("val_f1", "#54A24B", "macro-F1"), ("val_acc", "#9D6BB5", "accuracy")):
                ax[1, j].plot(M.index, M[k], color=c, label=l)
                ax[1, j].fill_between(M.index, M[k] - S[k], M[k] + S[k], color=c, alpha=.15, lw=0)
            ax[0, j].set_title(v)
            ax[1, j].set_xlabel("шаг")
        ax[0, 0].set_ylabel("loss"), ax[1, 0].set_ylabel("валидация")
        ax[0, 0].legend(frameon=False, fontsize=10), ax[1, 0].legend(frameon=False, fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / f"curves_{task}_{series}.png", dpi=170)
        plt.close(fig)
        # шум
        nd = pd.DataFrame(noise).query("task==@task and series==@series")
        kinds = list(nd["kind"].unique())
        fig, ax = plt.subplots(1, len(kinds), figsize=(3.6 * len(kinds) + 1.4, 3.5), sharey=True, squeeze=False)
        nm = dict(typos="опечатки, доля букв", drop="удаление, доля слов", gauss="гауссов шум, σ", blur="размытие, σ", dark="яркость, множитель")
        for a, k in zip(ax[0], kinds):
            for v in vs:
                q = nd[(nd["kind"] == k) & (nd["variant"] == v)]
                clean = np.mean([r["test"]["f1"] for r in vs[v].values()])
                a.plot([1 if k == "dark" else 0, *q["level"]], [clean, *q["f1"]], marker="o", ms=4, color=COL[v], label=v)
            if k == "dark":
                a.invert_xaxis()
            a.set_xlabel(nm[k])
        ax[0, 0].set_ylabel("macro-F1 на тесте")
        ax[0, -1].legend(frameon=False, fontsize=10, bbox_to_anchor=(1, 1), loc="upper left")
        fig.tight_layout()
        fig.savefig(OUT / f"noise_{task}_{series}.png", dpi=170)
        plt.close(fig)
        # разброс по фолдам
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        for j, (v, fr) in enumerate(vs.items()):
            y = np.array([r["fold"]["f1"] for r in fr.values()])
            ax.errorbar(j, y.mean(), yerr=ci(y), fmt="_", ms=22, color=COL[v], capsize=4)
            ax.scatter(np.full(len(y), j), y, s=16, color=COL[v], alpha=.6)
        ax.set_xticks(range(len(vs)), vs)
        ax.set_ylabel("macro-F1 по фолдам")
        fig.tight_layout()
        fig.savefig(OUT / f"folds_{task}_{series}.png", dpi=170)
        plt.close(fig)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(deltas).to_csv(OUT / "deltas.csv", index=False)
    pd.DataFrame(noise).to_csv(OUT / "noise.csv", index=False)
    print(s[["task", "series", "variant", "folds", "n_train", "cv_f1", "cv_sd", "test_f1", "test_sd", "manual_f1", "seconds"]].round(3).to_string())
    print(pd.DataFrame(deltas).round(3).to_string())


if __name__ == "__main__":
    main()
