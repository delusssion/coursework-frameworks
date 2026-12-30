"""Сравнение потерь на валидации: все варианты по шагам, R и R+S по эпохам.

python -m src.loss_compare -> reports/results/loss_compare_{image,text}.png, loss_compare.json
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.results import OUT
from src.train import K, ROOT

VARIANTS = (("R", "R", "#222222"), ("R+H", "R+H", "#E69F00"), ("R+small", "R+s", "#56B4E9"),
            ("R+H+small", "R+H+s", "#009E73"), ("R+S", "R+S", "#D55E00"), ("R+H+S", "R+H+S", "#9B3FA0"))


def curves(folder, task, variant, key):
    """Матрица «фолд × точка кривой»."""
    q = [json.loads((ROOT / "reports" / folder / f"{task}_main_{variant}_{f}.json").read_text())["curve"] for f in range(K)]
    return np.array([[p[key] for p in c] for c in q])


def ci(d):
    """Среднее и половина ширины 95 %-ного интервала по пяти фолдам (t = 2,776)."""
    return [float(d.mean()), float(2.776 * d.std(ddof=1) / len(d) ** .5)]


def main():
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 15, "axes.spines.top": False, "axes.spines.right": False})
    res = {}
    for task, title, ylim in (("image", "Фотографии, ResNet-18", (.28, 1.75)), ("text", "Тексты, TextCNN", (1.2, 1.52))):
        fig, ax = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
        for v, name, c in VARIANTS:
            ax[0].plot(curves("runs", task, v, "step")[0], curves("runs", task, v, "val_loss").mean(0), color=c, lw=2.4, label=name)
        ax[0].set(title="Все варианты, 1 200 шагов", xlabel="шаг", ylabel="потери (loss) на валидации", ylim=ylim)
        ax[0].legend(frameon=False, ncol=2)
        for folder, v, name, c, ls in (("runs", "R", "R, 1 200 шагов", "#222222", "-"), ("runs", "R+S", "R+S, 1 200 шагов", "#D55E00", "--"),
                                       ("runs_epochs", "R+S", "R+S, длинное обучение", "#D55E00", "-")):
            x, y = curves(folder, task, v, "epoch").mean(0), curves(folder, task, v, "val_loss").mean(0)
            ax[1].plot(x, y, color=c, ls=ls, lw=2.6, label=name)
            ax[1].plot(x[-1], y[-1], "o", color=c)
            below = v == "R" or (task == "text" and folder == "runs")
            ax[1].annotate(f"{y[-1]:.2f}".replace(".", ","), (x[-1], y[-1]), xytext=(-6, -24 if below else 12),
                           textcoords="offset points", color=c, weight="bold", ha="center")
        ax[1].set(title="R и R+S по эпохам", xlabel="эпоха (сколько раз сеть видела каждый пример)")
        ax[1].legend(frameon=False)
        fig.suptitle(title, fontsize=18)
        fig.tight_layout()
        fig.savefig(OUT / f"loss_compare_{task}.png", dpi=170)
        plt.close(fig)
        runs = (("runs", "R"), ("runs", "R+S"), ("runs_epochs", "R+S"))
        r, s, long = (curves(f, task, v, "val_loss") for f, v in runs)
        res[task] = dict(short=ci(s[:, -1] - r[:, -1]), equal=ci(long[:, -1] - r[:, -1]),
                         train=[float(curves(f, task, v, "train_loss")[:, -1].mean()) for f, v in runs],
                         min=[float(x.min(1).mean()) for x in (r, s, long)])
    (OUT / "loss_compare.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
