"""Дополнение к EDA: характерные слова классов, цвет и контраст фото. python -m src.eda_extra -> reports/eda_ext/"""
from collections import Counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.splits import RAW, ROOT, normalize

OUT = ROOT / "reports" / "eda_ext"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def words(top=10):
    d = pd.read_csv(RAW / "rusentitweet" / "rusentitweet_full.csv")
    c = {l: Counter(w for t in g["text"].map(normalize) for w in set(t.split()) if len(w) > 2) for l, g in d.groupby("label")}
    n = d["label"].value_counts()
    allc = sum(c.values(), Counter())
    fig, ax = plt.subplots(1, 5, figsize=(13, 3.6))
    rows = []
    for a, l in zip(ax, sorted(c)):
        # логарифм отношения шансов: доля твитов класса со словом против остальных классов
        sc = {w: np.log(((k + .5) / (n[l] + 1)) / ((allc[w] - k + .5) / (len(d) - n[l] + 1))) for w, k in c[l].items() if k >= max(5, .004 * n[l])}
        best = sorted(sc, key=sc.get, reverse=True)[:top][::-1]
        a.barh(best, [sc[w] for w in best], color="#4C78A8")
        a.set_title(l)
        a.set_xlabel("log отношения частот")
        rows += [dict(label=l, word=w, log_ratio=round(sc[w], 2), tweets=c[l][w]) for w in best[::-1]]
    fig.tight_layout()
    fig.savefig(OUT / "text_top_words.png", dpi=180)
    pd.DataFrame(rows).to_csv(OUT / "text_top_words.csv", index=False)


def colors():
    rows = []
    for p in sorted((RAW / "trashnet" / "dataset-resized").glob("*/*.jpg")):
        x = np.asarray(Image.open(p).convert("RGB").resize((256, 192)))
        h, g = cv2.cvtColor(x, cv2.COLOR_RGB2HSV), cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        rows.append(dict(label=p.parent.name, яркость=g.mean(), контраст=g.std(), насыщенность=h[..., 1].mean(),
                         резкость=np.log10(cv2.Laplacian(g, cv2.CV_64F).var() + 1)))
    d = pd.DataFrame(rows)
    d.groupby("label").agg(["mean", "std"]).round(2).to_csv(OUT / "image_color_contrast.csv")
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.4))
    ls = sorted(d["label"].unique())
    for a, c in zip(ax, d.columns[1:]):
        a.boxplot([d.loc[d["label"] == l, c] for l in ls], tick_labels=ls, showfliers=False, medianprops=dict(color="#E45756"))
        a.set_title(c)
        a.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(OUT / "image_color_contrast.png", dpi=180)
    print(d.groupby("label").mean().round(1))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    words()
    colors()
