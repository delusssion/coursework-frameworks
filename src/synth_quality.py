"""Качество синтетики: python -m src.synth_quality text|image -> reports/synthetic/

Тексты: перплексия символьной 5-граммной модели, обученной только на реальных твитах; KS-тест и тест
Манна–Уитни для длин; TF-IDF + SVD + t-SNE; согласие меток с классификатором, обученным на реальных данных.
Фото: FID и KID по признакам Inception v3, t-SNE, цветовые статистики.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import linalg, stats

from src.splits import ROOT, SEED, normalize

OUT = ROOT / "reports" / "synthetic"
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
COL = {"Исходные": "#4C78A8", "Ручные": "#E45756", "Синтетика": "#F2A93B"}


class CharLM:
    """Интерполированная символьная n-граммная модель (сглаживание Уиттена — Белла)."""
    def __init__(self, texts, n=5):
        self.n, self.c, self.t = n, Counter(), Counter()
        self.u = Counter()
        for s in texts:
            s = "\x02" * (n - 1) + s + "\x03"
            for i in range(n - 1, len(s)):
                for k in range(n):
                    h, g = s[i - k:i], s[i - k:i + 1]
                    if self.c[g] == 0:
                        self.u[h] += 1
                    self.c[g] += 1
                    self.t[h] += 1
        self.V = self.u[""] + 1

    def ppl(self, s):
        n, lp = self.n, 0.0
        s = "\x02" * (n - 1) + s + "\x03"
        for i in range(n - 1, len(s)):
            p = 1 / self.V
            for k in range(n):
                h = s[i - k:i]
                if self.t[h]:
                    p = (self.c[s[i - k:i + 1]] + self.u[h] * p) / (self.t[h] + self.u[h])
            lp += math.log(p)
        return math.exp(-lp / (len(s) - n + 1))


def tsne_plot(X, group, path, title):
    from sklearn.manifold import TSNE
    Z = TSNE(2, random_state=SEED, init="pca", perplexity=30).fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 5.2))
    for g, c in COL.items():
        m = np.asarray(group) == g
        ax.scatter(*Z[m].T, s=22 if g == "Ручные" else 7, c=c, alpha=0.9 if g == "Ручные" else 0.5, label=f"{g} ({m.sum()})",
                   lw=0, zorder=3 if g == "Ручные" else 1)
    ax.set(title=title, xticks=[], yticks=[], xlabel="t-SNE 1", ylabel="t-SNE 2")
    ax.legend(frameon=False, markerscale=1.8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def text():
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    r = pd.read_csv(ROOT / "data/splits/text_real.csv", dtype=str)
    cv, te = r[r["fold"] != "test"], r[r["fold"] == "test"]
    s = pd.read_csv(ROOT / "data/enriched/synthetic/texts.csv", dtype=str, keep_default_na=False)
    h = pd.read_csv(ROOT / "data/splits/text_manual.csv", dtype=str)
    N = lambda d: d["text"].map(normalize)
    lm = CharLM(N(cv))
    sets = {"реальный тест": te, "ручные": h, "синтетика: вся": s}
    sets.update({f"синтетика: {m}": g for m, g in s.groupby("method")})
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=60000)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced", C=2).fit(vec.fit_transform(N(cv)), cv["label"])
    wl = lambda d: N(d).str.split().str.len()
    rows = []
    for name, d in sets.items():
        p = N(d)[N(d) != ""].map(lm.ppl)
        pr = clf.predict(vec.transform(N(d)))
        ks, mw = stats.ks_2samp(wl(cv), wl(d)), stats.mannwhitneyu(wl(cv), wl(d))
        toks = [w for t in N(d) for w in t.split()]
        rows.append(dict(набор=name, n=len(d), перплексия_медиана=p.median(), перплексия_среднее=p.mean(), слов_медиана=wl(d).median(),
                         KS=ks.statistic, KS_p=ks.pvalue, MW_p=mw.pvalue, уникальных_слов_доля=len(set(toks)) / len(toks),
                         согласие_с_классификатором=accuracy_score(d["label"], pr), macro_f1_классификатора=f1_score(d["label"], pr, average="macro")))
    t = pd.DataFrame(rows).round(4)
    t.to_csv(OUT / "text_quality.csv", index=False)
    print(t.to_string())
    a = pd.concat([cv.sample(1500, random_state=SEED).assign(g="Исходные"), s.sample(1500, random_state=SEED).assign(g="Синтетика"), h.assign(g="Ручные")])
    tsne_plot(TruncatedSVD(50, random_state=SEED).fit_transform(vec.transform(N(a))), a["g"], OUT / "text_tsne.png", "t-SNE текстов (TF-IDF, 50 компонент)")
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for g, d in (("Исходные", cv), ("Ручные", h), ("Синтетика", s)):
        ax[0].hist(wl(d).clip(upper=35), bins=range(0, 37, 2), density=True, histtype="step", lw=1.8, color=COL[g], label=g)
        ax[1].hist(N(d)[N(d) != ""].map(lm.ppl).clip(upper=60) if g != "Исходные" else N(te).map(lm.ppl).clip(upper=60), bins=30, density=True,
                   histtype="step", lw=1.8, color=COL[g], label="Реальный тест" if g == "Исходные" else g)
    ax[0].set(xlabel="Слов в тексте", ylabel="Плотность")
    ax[1].set(xlabel="Перплексия", ylabel="Плотность")
    for x in ax:
        x.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "text_dist.png", dpi=180)


def features(paths):
    import torch
    from PIL import Image
    from torchvision.models import Inception_V3_Weights, inception_v3
    m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    m.eval().to("mps")
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            a = np.stack([np.asarray(Image.open(ROOT / p).convert("RGB").resize((299, 299), Image.BILINEAR)) for p in paths[i:i + 32]])
            x = torch.from_numpy(a).permute(0, 3, 1, 2).float().to("mps") / 255
            x = (x - torch.tensor([.485, .456, .406], device="mps")[:, None, None]) / torch.tensor([.229, .224, .225], device="mps")[:, None, None]
            out.append(m(x).cpu())
    return torch.cat(out).double().numpy()


def fid(a, b):
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # след корня из Ca·Cb через собственные значения симметричной формы
    w, v = linalg.eigh(ca)
    ra = (v * np.sqrt(w.clip(0))) @ v.T
    tr = np.sqrt(linalg.eigvalsh(ra @ cb @ ra).clip(0)).sum()
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * tr)


def kid(a, b, n=500, reps=20):
    rng, k, o = np.random.default_rng(SEED), lambda x, y: (x @ y.T / x.shape[1] + 1) ** 3, []
    n = min(n, len(a), len(b))
    for _ in range(reps):
        x, y = a[rng.choice(len(a), n, False)], b[rng.choice(len(b), n, False)]
        kx, ky = k(x, x), k(y, y)
        o.append((kx.sum() - np.trace(kx) + ky.sum() - np.trace(ky)) / (n * (n - 1)) - 2 * k(x, y).mean())
    return float(np.mean(o))


def image():
    r = pd.read_csv(ROOT / "data/splits/image_real.csv")
    s = pd.read_csv(ROOT / "data/enriched/synthetic/images.csv")
    h = pd.read_csv(ROOT / "data/splits/image_manual.csv")
    F = {k: features(d["path"].tolist()) for k, d in dict(r=r, s=s, h=h).items()}
    p = np.random.default_rng(SEED).permutation(len(r))
    half = len(r) // 2
    pairs = {"реальные: две случайные половины": (F["r"][p[:half]], F["r"][p[half:]]), "синтетика: вся": (F["r"], F["s"])}
    pairs.update({f"синтетика: {m}": (F["r"], F["s"][(s["method"] == m).values]) for m in s["method"].unique()})
    pairs["ручные (n мало, только KID)"] = (F["r"], F["h"])
    rows = [dict(сравнение=k, n=len(b), FID=fid(a, b) if len(b) > 100 else None, KID_x1000=1000 * kid(a, b)) for k, (a, b) in pairs.items()]
    for c in sorted(r["label"].unique()):
        rows.append(dict(сравнение=f"класс {c}", n=int((s["label"] == c).sum()), FID=fid(F["r"][(r["label"] == c).values], F["s"][(s["label"] == c).values]),
                         KID_x1000=1000 * kid(F["r"][(r["label"] == c).values], F["s"][(s["label"] == c).values])))
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(F["r"])
    clf = LogisticRegression(max_iter=500, C=0.01).fit(sc.transform(F["r"]), r["label"])
    pr = clf.predict(sc.transform(F["s"]))
    s["agree"] = pr == s["label"]
    ag = s.pivot_table(index="label", columns="method", values="agree", margins=True).round(3)
    ag.to_csv(OUT / "image_label_agreement.csv")
    t = pd.DataFrame(rows).round(2)
    t.to_csv(OUT / "image_quality.csv", index=False)
    print(t.to_string(), ag, sep="\n")
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(SEED)
    i, j = rng.choice(len(r), 1200, False), rng.choice(len(s), 1200, False)
    X = np.concatenate([F["r"][i], F["s"][j], F["h"]])
    tsne_plot(PCA(50, random_state=SEED).fit_transform(X), ["Исходные"] * 1200 + ["Синтетика"] * 1200 + ["Ручные"] * len(h), OUT / "image_tsne.png",
              "t-SNE фото (признаки Inception v3)")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"text": text, "image": image}[sys.argv[1]]()
