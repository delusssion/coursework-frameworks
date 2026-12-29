"""Обучение с нуля на шести вариантах датасета, 5 фолдов, единый бюджет шагов.

python -m src.train --task text                      # все варианты и фолды
python -m src.train --task image --variant R --fold 0
python -m src.train --task text --series small       # серия «мало исходных данных»

Каждый запуск пишет reports/runs/<task>_<series>_<variant>_<fold>.json; готовые пропускаются.
Предобученные веса не используются: все веса инициализируются случайно от SEED + fold.
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
SYN = ROOT / "data" / "enriched" / "synthetic"
RUNS = ROOT / "reports" / "runs"
CACHE = ROOT / "data" / "cache"
SEED, K = 42, 5
DEV = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

# R — исходные, H — ручные, s — синтетика в объёме H, S — вся синтетика
VARIANTS = {"R": "", "R+H": "H", "R+s": "s", "R+H+s": "Hs", "R+S": "S", "R+H+S": "HS"}
LABELS = {"text": ["negative", "neutral", "positive", "skip", "speech"],
          "image": ["cardboard", "glass", "metal", "paper", "plastic", "trash"]}
CFG = {
    "text": dict(steps=1200, eval_every=60, batch=64, lr=1e-3, wd=1e-2, smooth=0.0, small=300),
    "image": dict(steps=1200, eval_every=60, batch=64, lr=1e-3, wd=5e-2, smooth=0.1, small=300, size=128),
}


# ---------------------------------------------------------------- тексты
MAXLEN = 48


def tok(s: str) -> list[str]:
    s = str(s).lower().replace("ё", "е")
    s = re.sub(r"https?://\S+", " urltok ", s)
    s = re.sub(r"@\w+", " usertok ", s)
    return re.findall(r"\w+|[^\w\s]", s)[:MAXLEN]


class TextEnc:
    """Слово = его индекс в словаре train + хеши символьных триграмм (для редких форм и опечаток)."""
    B, G = 20000, 10

    def __init__(self, texts):
        c = Counter(w for t in texts for w in tok(t))
        self.v = {w: i + 2 for i, (w, n) in enumerate(c.most_common(20000)) if n >= 2}

    def __call__(self, texts):
        import zlib
        w = np.zeros((len(texts), MAXLEN), np.int64)
        g = np.zeros((len(texts), MAXLEN, self.G), np.int64)
        for i, t in enumerate(texts):
            for j, x in enumerate(tok(t)):
                w[i, j] = self.v.get(x, 1)
                p = f"<{x}>"
                for k, a in enumerate([p[m:m + 3] for m in range(len(p) - 2)][:self.G]):
                    g[i, j, k] = 1 + zlib.crc32(a.encode()) % (self.B - 1)
        return torch.from_numpy(w), torch.from_numpy(g)


class TextCNN(nn.Module):
    def __init__(self, vocab, n, d=128, ch=128):
        super().__init__()
        self.w = nn.Embedding(vocab, d, padding_idx=0)
        self.g = nn.Embedding(TextEnc.B, d, padding_idx=0)
        self.c = nn.ModuleList(nn.Conv1d(d, ch, k, padding=k // 2) for k in (1, 3, 5))
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(3 * ch, n)

    def forward(self, x):
        w, g = x
        cnt = (g > 0).sum(2, keepdim=True).clamp(min=1)
        e = self.drop(self.w(w) + self.g(g).sum(2) / cnt).transpose(1, 2)
        mask = (w == 0).unsqueeze(1)
        h = [F.relu(c(e)).masked_fill(mask, 0).amax(2) for c in self.c]
        return self.out(self.drop(torch.cat(h, 1)))


def text_noise(texts, kind, level, seed=SEED):
    r = np.random.default_rng(seed)
    abc = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
    out = []
    for t in texts:
        if kind == "typos":
            s = []
            for c in str(t):
                if c.isalpha() and r.random() < level:
                    a = r.integers(3)
                    s += [] if a == 0 else ([c, c] if a == 1 else [abc[r.integers(len(abc))]])
                else:
                    s.append(c)
            out.append("".join(s))
        else:
            ws = str(t).split()
            out.append(" ".join([x for x in ws if r.random() >= level] or ws[:1]))
    return out


# ---------------------------------------------------------------- изображения
def load_images(paths, size):
    """Вся картинка -> size×size, uint8. Кэш по списку путей."""
    import hashlib
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.md5((str(size) + "|".join(f"{p}:{(ROOT / p).stat().st_mtime_ns}" for p in paths)).encode()).hexdigest()[:16]
    f = CACHE / f"img_{key}.npy"
    if not f.exists():
        a = np.stack([np.asarray(Image.open(ROOT / p).convert("RGB").resize((size, size), Image.BILINEAR)) for p in paths])
        np.save(f, a)
    return torch.from_numpy(np.load(f)).permute(0, 3, 1, 2)


def img_norm(x):
    return (x.float() / 255 - 0.5) / 0.25


def img_train_aug(x):
    """Одинаковые для всех вариантов случайные отражения и сдвиг."""
    if torch.rand(1).item() < 0.5:
        x = x.flip(3)
    if torch.rand(1).item() < 0.5:
        x = x.flip(2)
    p = x.shape[2] // 8
    i, j = torch.randint(0, 2 * p + 1, (2,)).tolist()
    n = x.shape[2]
    return F.pad(x, (p, p, p, p), mode="replicate")[:, :, i:i + n, j:j + n]


def image_noise(x, kind, level, seed=SEED):
    f = x.float()
    if kind == "gauss":
        f = f + torch.randn(f.shape, generator=torch.Generator().manual_seed(seed)) * level
    elif kind == "blur":
        from torchvision.transforms.functional import gaussian_blur
        f = gaussian_blur(f, 2 * int(3 * level) + 1, level)
    elif kind == "dark":
        f = f * level
    return f.clamp(0, 255).to(torch.uint8)


NOISE = {"text": [("typos", 0.05), ("typos", 0.10), ("typos", 0.20), ("drop", 0.10), ("drop", 0.20), ("drop", 0.40)],
         "image": [("gauss", 10), ("gauss", 25), ("gauss", 50), ("blur", 1), ("blur", 2), ("blur", 3),
                   ("dark", 0.7), ("dark", 0.5), ("dark", 0.3)]}


# ---------------------------------------------------------------- данные варианта
def read(task):
    r = pd.read_csv(SPLITS / f"{task}_real.csv", dtype={"id": str, "fold": str})
    h = pd.read_csv(SPLITS / f"{task}_manual.csv", dtype={"id": str, "fold": str})
    p = SYN / ("texts.csv" if task == "text" else "images.csv")
    s = pd.read_csv(p, dtype=str, keep_default_na=False) if p.exists() else None
    return r, h, s


def compose(task, variant, fold, series):
    """Обучающая часть. Синтетика с исходником вне train данного фолда не используется."""
    r, h, s = read(task)
    tr, ev, te = r[~r["fold"].isin([str(fold), "test"])], r[r["fold"] == str(fold)], r[r["fold"] == "test"]
    fit, val = tr[tr["val"] == 0], tr[tr["val"] == 1]
    r_ids = set(fit["id"])
    if series == "small":
        fit, _ = train_test_split(fit, train_size=CFG[task]["small"], stratify=fit["label"], random_state=SEED)
    htr, hev = h[h["fold"] != str(fold)], h[h["fold"] == str(fold)]
    parts, flags = [fit.assign(part="R")], VARIANTS[variant]
    if "H" in flags:
        parts.append(htr.assign(part="H"))
    if "s" in flags or "S" in flags:
        if s is None:
            raise SystemExit("Нет синтетики в data/enriched/synthetic")
        ok = s[s["source_ids"].map(lambda x: set(filter(None, x.split("|"))) <= r_ids)]
        if "s" in flags:                       # те же классы и то же число, что у ручных данных
            ok = pd.concat([ok[ok["label"] == c].sample(n, random_state=SEED + fold)
                            for c, n in htr["label"].value_counts().items()])
        parts.append(ok.assign(part="S"))
    return pd.concat(parts, ignore_index=True), val, ev, te, hev


class PeakRSS:
    """Пиковая память процесса и выделенная память MPS за время обучения."""
    def __enter__(self):
        self.rss = self.mps = 0
        self.stop = threading.Event()
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def _run(self):
        p = psutil.Process()
        while not self.stop.wait(0.2):
            self.rss = max(self.rss, p.memory_info().rss)
            if DEV == "mps":
                self.mps = max(self.mps, torch.mps.driver_allocated_memory())

    def __exit__(self, *a):
        self.stop.set()
        self.t.join()


def run(task, variant, fold, series="main", steps=None, save=True):
    cfg, labels = dict(CFG[task]), LABELS[task]
    if steps:
        cfg["steps"] = steps
    # на macOS имена R+s и R+S совпадают: малую синтетику пишем как R+small
    tag = variant + "mall" if variant.endswith("s") else variant
    out = RUNS / f"{task}_{series}_{tag}_{fold}.json"
    if save and out.exists():
        return json.loads(out.read_text())
    train, val, ev, te, hev = compose(task, variant, fold, series)
    y = {n: torch.tensor([labels.index(l) for l in d["label"]]) for n, d in
         dict(train=train, val=val, fold=ev, test=te, manual=hev).items()}
    torch.manual_seed(SEED + fold)
    np.random.seed(SEED + fold)
    if task == "text":
        enc = TextEnc(train["text"])
        x = {n: enc(d["text"].tolist()) for n, d in dict(train=train, val=val, fold=ev, test=te, manual=hev).items()}
        model = TextCNN(len(enc.v) + 2, len(labels))
        pick = lambda t, i: tuple(a[i].to(DEV) for a in t)
        prep = aug = lambda b: b
    else:
        x = {n: load_images(d["path"].tolist(), cfg["size"]) for n, d in dict(train=train, val=val, fold=ev, test=te, manual=hev).items()}
        model = resnet18(weights=None, num_classes=len(labels))
        pick = lambda t, i: t[i].to(DEV)
        prep, aug = img_norm, lambda b: img_norm(img_train_aug(b))
    model.to(DEV)
    n = len(y["train"])
    # вес класса — по корню из обратной частоты, считается только по train
    cnt = torch.bincount(y["train"], minlength=len(labels)).float()
    cw = (cnt.sum() / cnt).sqrt()
    cw = (cw / cw.mean()).to(DEV)
    decay = [p for p in model.parameters() if p.ndim > 1]
    rest = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["wd"]}, {"params": rest, "weight_decay": 0}], lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=cfg["steps"], pct_start=0.1)

    @torch.no_grad()
    def predict(t):
        model.eval()
        m = len(t[0]) if task == "text" else len(t)
        r = torch.cat([model(prep(pick(t, slice(i, i + 256)))).float().cpu() for i in range(0, m, 256)])
        model.train()
        return r

    def score(t, yy):
        lo = predict(t)
        p = lo.argmax(1)
        return dict(loss=F.cross_entropy(lo, yy).item(), acc=accuracy_score(yy, p),
                    f1=f1_score(yy, p, average="macro", labels=range(len(labels)), zero_division=0)), p

    curve, best, state = [], -1.0, None
    order, t0, run_loss = torch.empty(0, dtype=torch.long), time.time(), []
    model.train()
    with PeakRSS() as mem:
        for step in range(1, cfg["steps"] + 1):
            if len(order) < cfg["batch"]:
                order = torch.cat([order, torch.randperm(n)])
            idx, order = order[:cfg["batch"]], order[cfg["batch"]:]
            loss = F.cross_entropy(model(aug(pick(x["train"], idx))), y["train"][idx].to(DEV), weight=cw,
                                   label_smoothing=cfg["smooth"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            run_loss.append(loss.detach())
            if step % cfg["eval_every"] == 0:
                s, _ = score(x["val"], y["val"])
                curve.append(dict(step=step, epoch=step * cfg["batch"] / n, train_loss=torch.stack(run_loss).mean().item(),
                                  val_loss=s["loss"], val_acc=s["acc"], val_f1=s["f1"]))
                run_loss = []
                if s["f1"] > best:
                    best, best_step = s["f1"], step
                    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    secs = time.time() - t0
    model.load_state_dict(state)
    res = dict(task=task, series=series, variant=variant, fold=fold, cfg=cfg, n_train=n,
               parts=train["part"].value_counts().to_dict(), class_counts=train["label"].value_counts().to_dict(),
               epochs=cfg["steps"] * cfg["batch"] / n, best_step=best_step, seconds=secs,
               peak_rss_mb=mem.rss / 2**20, peak_mps_mb=mem.mps / 2**20,
               params=sum(p.numel() for p in model.parameters()), device=DEV, curve=curve,
               env=dict(torch=torch.__version__, python=platform.python_version(), machine=platform.machine()))
    pf = {}
    for part in ("fold", "test", "manual"):
        s, p = score(x[part], y[part])
        res[part] = s
        pf[part] = dict(y=y[part].tolist(), p=p.tolist())
        res[part]["f1_per_class"] = f1_score(y[part], p, average=None, labels=range(len(labels)), zero_division=0).tolist()
    res["pred"] = pf
    res["noise"] = []
    for kind, lvl in NOISE[task]:
        xt = enc(text_noise(te["text"], kind, lvl)) if task == "text" else image_noise(x["test"], kind, lvl)
        s, _ = score(xt, y["test"])
        res["noise"].append(dict(kind=kind, level=lvl, **s))
    if save:
        RUNS.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, ensure_ascii=False))
    print(f"{task} {series} {variant:6} f{fold} n={n} {secs:.0f}s best@{best_step} val={best:.3f} "
          f"fold={res['fold']['f1']:.3f} test={res['test']['f1']:.3f} manual={res['manual']['f1']:.3f}", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["text", "image"], required=True)
    ap.add_argument("--series", choices=["main", "small"], default="main")
    ap.add_argument("--variant", choices=list(VARIANTS))
    ap.add_argument("--fold", type=int)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args()
    vs = [a.variant] if a.variant else [v for v in VARIANTS if a.series == "main" or "S" not in v]
    for f in ([a.fold] if a.fold is not None else range(K)):
        for v in vs:
            run(a.task, v, f, a.series, a.steps, not a.no_save)
