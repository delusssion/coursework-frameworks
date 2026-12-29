"""Синтетические фото для TrashNet.

python -m src.synth_image backgrounds  # фоны, SD-Turbo text2img
python -m src.synth_image diffusion    # SD-Turbo img2img от фото train
python -m src.synth_image classic      # замена фона (вырезка + растушёвка + тень) и аугментации, до четверти
python -m src.synth_image finalize     # -> data/enriched/synthetic/images.csv
"""
from __future__ import annotations

import json
import random
import sys
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from src.splits import K, ROOT, SEED

SYN = ROOT / "data" / "enriched" / "synthetic"
IMG, BG, LOG = SYN / "images", SYN / "backgrounds", SYN / "images_raw.jsonl"
MODEL = "stabilityai/sd-turbo"
LABELS = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
N = {"diffusion": 80, "background": 9, "augment": 9}       # на класс и фолд
W, H = 512, 384

PLACES = ["on dark asphalt", "on green grass", "on a wooden table", "on a concrete floor", "on sand", "on a kitchen counter",
          "on dry autumn leaves", "on a grey carpet", "on a metal shelf", "on wet pavement", "on a blue tablecloth", "on gravel"]
LIGHT = ["daylight", "overcast light", "warm indoor lamp light", "camera flash", "evening light", "side sunlight with soft shadow"]
WHAT = {"cardboard": "a piece of brown corrugated cardboard packaging", "glass": "an empty glass bottle or jar",
        "metal": "metal waste, tin can or crumpled aluminium foil", "paper": "waste paper, sheet, envelope or newspaper",
        "plastic": "an empty plastic bottle or container", "trash": "dirty non-recyclable household waste, used wrapper"}
STRENGTH = 0.5      # 2 шага из 4; при 0.75 на пробной партии модель меняла класс предмета


def pipe(kind):
    import torch
    from diffusers import StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
    cls = StableDiffusionPipeline if kind == "t" else StableDiffusionImg2ImgPipeline
    p = cls.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16", safety_checker=None).to("mps")
    p.set_progress_bar_config(disable=True)
    return p, torch


def pool():
    d = pd.read_csv(ROOT / "data/splits/image_real.csv", dtype={"fold": str})
    return d[(d["fold"] != "test") & (d["val"] == 0)]


def rows_done():
    return {json.loads(l)["file"] for l in LOG.open()} if LOG.exists() else set()


def log(**r):
    with LOG.open("a") as f:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")


def backgrounds():
    BG.mkdir(parents=True, exist_ok=True)
    p, torch = pipe("t")
    for i, pl in enumerate(PLACES):
        for j in range(3):
            f = BG / f"bg{i:02d}_{j}.jpg"
            if not f.exists():
                pr = f"empty surface, top view photo, {pl.replace('on a ', '').replace('on ', '')}, {LIGHT[(i + j) % 6]}, no objects"
                p(pr, num_inference_steps=2, guidance_scale=0.0, width=W, height=H,
                  generator=torch.Generator().manual_seed(SEED + i * 10 + j)).images[0].save(f, quality=92)
                log(file=str(f.relative_to(ROOT)), method="bg", prompt=pr, seed=SEED + i * 10 + j, model=MODEL)


def diffusion(limit=None):
    IMG.mkdir(parents=True, exist_ok=True)
    p, torch = pipe("i")
    d, have, t0, n = pool(), rows_done(), time.time(), 0
    for k in range(N["diffusion"]):                       # по кругу, чтобы любой срез был сбалансирован
        for li, label in enumerate(LABELS):
            for f in range(K):
                name = IMG / f"sd_{label}_{f}_{k:03d}.jpg"
                if str(name.relative_to(ROOT)) in have:
                    continue
                seed = SEED * 10**6 + li * 10**5 + f * 10**4 + k
                r = random.Random(seed)
                cell = d[(d["label"] == label) & (d["fold"] == str(f))].sample(frac=1, random_state=li * 10 + f)
                src = cell.iloc[k % len(cell)]
                init, bg, place = np.asarray(Image.open(ROOT / src["path"]).convert("RGB").resize((W, H))), "", ""
                if k % 5 in (1, 3):                    # 2 кадра из 5 — сначала перенос на другой фон
                    m = cut(init)
                    if m is not None:
                        bg = r.choice(sorted(x.name for x in BG.glob("*.jpg")))
                        place = " " + PLACES[int(bg[2:4])]
                        init = paste(init, m, np.asarray(Image.open(BG / bg).convert("RGB")), r)
                st = STRENGTH
                pr = f"photo of {WHAT[label]}{place}, {r.choice(LIGHT)}, realistic amateur snapshot, single object"
                im = p(pr, image=Image.fromarray(init), strength=st, num_inference_steps=4,
                       guidance_scale=0.0, generator=torch.Generator().manual_seed(seed)).images[0]
                im.save(name, quality=92)
                log(file=str(name.relative_to(ROOT)), label=label, fold=f, method="diffusion", source_ids=src["id"], prompt=pr,
                    strength=st, background=bg, seed=seed, model=MODEL)
                n += 1
                if n % 60 == 0:
                    print(n, f"{(time.time() - t0) / n:.2f} с/фото", flush=True)
                if limit and n >= limit:
                    return


def cut(rgb):
    """Маска предмета: отличие от фона, оценённого по краям, затем GrabCut."""
    small = cv2.resize(rgb, (256, 192))
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    yy, xx = np.mgrid[0:192, 0:256] / 256.0
    A = np.stack([np.ones_like(xx), xx, yy, xx * yy, xx**2, yy**2], -1)
    e = np.zeros((192, 256), bool)
    e[:10], e[-10:], e[:, :10], e[:, -10:] = True, True, True, True
    bgm = np.stack([A @ np.linalg.lstsq(A[e], lab[..., c][e], rcond=None)[0] for c in range(3)], -1)
    dist = np.linalg.norm(lab - bgm, axis=2)
    m = np.full((192, 256), cv2.GC_PR_BGD, np.uint8)
    m[dist > 14] = cv2.GC_PR_FGD
    m[dist > 40] = cv2.GC_FGD
    m[:3], m[-3:], m[:, :3], m[:, -3:] = 0, 0, 0, 0
    if (m == cv2.GC_FGD).sum() < 50:
        return None
    cv2.grabCut(small, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    b = np.isin(m, (1, 3)).astype(np.uint8)
    b = cv2.morphologyEx(cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((3, 3))), cv2.MORPH_CLOSE, np.ones((9, 9)))
    k, cc, st, _ = cv2.connectedComponentsWithStats(b)
    if k < 2:
        return None
    b = (cc == 1 + st[1:, 4].argmax()).astype(np.uint8)
    c, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    b = cv2.drawContours(np.zeros_like(b), c, -1, 1, -1)
    if not 0.05 < b.mean() < 0.75:
        return None
    return cv2.resize(b.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)


def paste(rgb, mask, bg, r):
    M = cv2.getRotationMatrix2D((W / 2, H / 2), r.uniform(-25, 25), r.uniform(0.7, 1.0))
    M[:, 2] += [r.uniform(-40, 40), r.uniform(-30, 30)]
    o = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    a = cv2.warpAffine(mask, M, (W, H))
    a = cv2.GaussianBlur(cv2.erode(a, np.ones((3, 3))), (0, 0), 1.5)[..., None]       # растушёвка края
    sh = cv2.GaussianBlur(np.roll(a[..., 0], (8, 6), (0, 1)), (0, 0), 9)[..., None]    # мягкая тень
    b = bg.astype(np.float32) * (1 - 0.45 * sh)
    o *= np.clip((bg.mean() / 150) ** 0.35, 0.75, 1.15)                                # яркость под фон
    return np.clip(o * a + b * (1 - a), 0, 255).astype(np.uint8)


def augment1(rgb, r):
    M = cv2.getRotationMatrix2D((W / 2, H / 2), r.uniform(-30, 30), r.uniform(0.85, 1.25))
    M[:, 2] += [r.uniform(-30, 30), r.uniform(-25, 25)]
    x = cv2.warpAffine(rgb, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    h = cv2.cvtColor(x, cv2.COLOR_RGB2HSV).astype(np.float32)
    h[..., 1] *= r.uniform(0.6, 1.4)
    x = cv2.cvtColor(np.clip(h, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    x = (x - 128) * r.uniform(0.75, 1.25) + 128 * r.uniform(0.75, 1.2)
    return np.clip(x + np.random.default_rng(r.randrange(10**9)).normal(0, r.uniform(0, 10), x.shape), 0, 255).astype(np.uint8)


def classic():
    IMG.mkdir(parents=True, exist_ok=True)
    d, have, bgs, bad = pool(), rows_done(), sorted(BG.glob("*.jpg")), 0
    for li, label in enumerate(LABELS):
        for f in range(K):
            cell = d[(d["label"] == label) & (d["fold"] == str(f))].sample(frac=1, random_state=100 + li * 10 + f)
            for method in ("background", "augment"):
                k = 0
                for src in list(cell.itertuples()) * 3:
                    if k >= N[method]:
                        break
                    seed = SEED * 10**7 + li * 10**5 + f * 10**4 + k + (5000 if method == "augment" else 0)
                    r = random.Random(seed)
                    name = IMG / f"{method[:2]}_{label}_{f}_{k:03d}.jpg"
                    rgb = np.asarray(Image.open(ROOT / src.path).convert("RGB").resize((W, H)))
                    extra = {}
                    if method == "background":
                        m = cut(rgb)
                        if m is None:
                            bad += 1
                            continue
                        b = r.choice(bgs)
                        extra = {"background": b.name}
                        x = paste(rgb, m, np.asarray(Image.open(b).convert("RGB")), r)
                    else:
                        x = augment1(rgb, r)
                    k += 1
                    if str(name.relative_to(ROOT)) not in have:
                        Image.fromarray(x).save(name, quality=92)
                        log(file=str(name.relative_to(ROOT)), label=label, fold=f, method=method, source_ids=src.id, seed=seed, model="", **extra)
    print("вырезка не удалась:", bad)


def class_check(s):
    """Вероятность заявленного класса: признаки Inception v3 + логистическая регрессия.
    Для синтетики из фолда f классификатор обучен только на реальных фото фолда f, поэтому
    отбор не использует данные фолда, на котором потом оценивают модель."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from src.synth_quality import features
    d, out = pool(), pd.Series(1.0, index=s.index)
    Fr, Fs = features(d["path"].tolist()), features(s["file"].tolist())
    for f in range(K):
        a, b = (d["fold"] == str(f)).values, (s["fold"] == f).values
        c = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000, class_weight="balanced")).fit(Fr[a], d["label"][a])
        pr = c.predict_proba(Fs[b])
        out[b] = pr[np.arange(b.sum()), [list(c.classes_).index(l) for l in s["label"][b]]]
    return out


def finalize():
    """Автоматический отбор: почти однотонные кадры, повторы (pHash), копии исходника; список ручного брака — rejected_manual.txt."""
    import imagehash
    s = pd.DataFrame(x for x in map(json.loads, LOG.open()) if x["method"] != "bg").drop_duplicates("file")
    man = SYN / "rejected_manual.txt"
    manual = set(man.read_text().split()) if man.exists() else set()
    paths = pool().set_index("id")["path"]
    s["p_class"] = class_check(s).round(4)
    seen, why = {}, []
    for r in s.itertuples():
        im = Image.open(ROOT / r.file)
        h = imagehash.phash(im)
        src = imagehash.phash(Image.open(ROOT / paths[r.source_ids]))
        q = "брак при просмотре" if r.file.split("/")[-1] in manual else "однотонный" if np.asarray(im.convert("L")).std() < 12 else \
            "класс не распознан" if r.p_class < 0.10 else "повтор" if str(h) in seen else "копия исходника" if h == src else ""
        seen[str(h)] = 1
        why.append(q)
    s["reject"] = why
    print(pd.crosstab(s["method"], s["reject"].replace("", "принято")))
    o = s[s["reject"] == ""].drop(columns="reject").rename(columns={"file": "path"}).reset_index(drop=True)
    o.insert(0, "id", [f"si{i:05d}" for i in range(len(o))])
    o.to_csv(SYN / "images.csv", index=False)
    print(len(o), pd.crosstab(o["label"], o["method"], margins=True), sep="\n")


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "diffusion":
        diffusion(int(a[2]) if len(a) > 2 else None)
    else:
        globals()[a[1]]()
