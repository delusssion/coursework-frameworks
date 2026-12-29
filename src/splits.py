"""Фиксированные разбиения: 5 фолдов + отложенный реальный тест.

Запуск: python -m src.splits  ->  data/splits/{text,image}_{real,manual}.csv

* Тексты: из RuSentiTweet убраны повторы (после нормализации) и тексты с
  конфликтующими метками; стратифицированно взяты 3 000 для CV и 1 000 для теста.
* Фото: весь TrashNet без фото, продублированных в разных классах. Почти-дубликаты
  (reports/eda_before/image_near_duplicates.csv) всегда лежат в одной группе.
* Ручные данные тоже делятся на 5 фолдов: 4/5 идут в обучение, 1/5 — проверка
  на данных другого домена.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REAL = ROOT / "data" / "enriched" / "real"
OUT = ROOT / "data" / "splits"
SEED = 42
K = 5
N_TEXT, N_TEXT_TEST = 3000, 1000


def normalize(s: str) -> str:
    s = re.sub(r"https?://\S+|@\w+", " ", str(s).lower().replace("ё", "е"))
    return re.sub(r"[^\w]+", " ", s).strip()


def _folds(df: pd.DataFrame) -> pd.Series:
    fold = pd.Series(-1, index=df.index)
    for f, (_, va) in enumerate(StratifiedKFold(K, shuffle=True, random_state=SEED).split(df, df["label"])):
        fold.iloc[va] = f
    return fold


def _val(df: pd.DataFrame) -> pd.Series:
    """Фиксированные 10 % CV-части — внутренняя валидация (выбор весов). Из них синтетика не строится."""
    cv = df[df["fold"] != "test"]
    key = cv["label"] + cv["fold"]
    if "group" in df:                          # группа почти-дубликатов целиком в одной части
        single = cv["group"].map(cv["group"].value_counts()) == 1
        cv, key = cv[single], key[single]
    _, va = train_test_split(cv.index, test_size=round(0.1 * (df["fold"] != "test").sum()), stratify=key, random_state=SEED)
    return df.index.isin(va).astype(int)


def text_real() -> pd.DataFrame:
    df = pd.read_csv(RAW / "rusentitweet" / "rusentitweet_full.csv", dtype={"id": str})
    df["norm"] = df["text"].map(normalize)
    df = df[df["norm"] != ""]
    df = df[df.groupby("norm")["label"].transform("nunique") == 1].drop_duplicates("norm")
    pool, _ = train_test_split(df, train_size=N_TEXT + N_TEXT_TEST, stratify=df["label"], random_state=SEED)
    cv, test = train_test_split(pool, test_size=N_TEXT_TEST, stratify=pool["label"], random_state=SEED)
    cv = cv.assign(fold=_folds(cv).astype(str))
    out = pd.concat([cv, test.assign(fold="test")])
    return out[["id", "text", "label", "fold"]].reset_index(drop=True)


def image_real() -> pd.DataFrame:
    base = RAW / "trashnet" / "dataset-resized"
    rows = [{"id": p.name, "path": str(p.relative_to(ROOT)), "label": p.parent.name}
            for p in sorted(base.glob("*/*.jpg"))]
    df = pd.DataFrame(rows)
    dup = pd.read_csv(ROOT / "reports" / "eda_before" / "image_near_duplicates.csv")
    cross = dup[(dup["label_a"] != dup["label_b"]) & (dup["dist"] == 0)]
    df = df[~df["id"].isin(set(cross["a"]) | set(cross["b"]))].reset_index(drop=True)
    parent = {i: i for i in df["id"]}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for r in dup.itertuples():
        if r.a in parent and r.b in parent:
            parent[find(r.a)] = find(r.b)
    df["group"] = df["id"].map(find)
    outer = StratifiedGroupKFold(7, shuffle=True, random_state=SEED)      # 1/7 — отложенный тест
    tr, te = next(outer.split(df, df["label"], df["group"]))
    df["fold"] = "test"
    cv = df.iloc[tr]
    for f, (_, va) in enumerate(StratifiedGroupKFold(K, shuffle=True, random_state=SEED)
                                .split(cv, cv["label"], cv["group"])):
        df.loc[cv.index[va], "fold"] = str(f)
    return df


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t, i = text_real(), image_real()
    t["val"], i["val"] = _val(t), _val(i)
    t.to_csv(OUT / "text_real.csv", index=False)
    i.to_csv(OUT / "image_real.csv", index=False)
    mt = pd.read_csv(REAL / "texts_labeled.csv").rename(columns={"item_id": "id"})[["id", "text", "label"]]
    mi = pd.read_csv(REAL / "images_labeled.csv").rename(columns={"item_id": "id"})
    mi["path"] = "data/enriched/real/" + mi["file"]
    mi = mi[["id", "path", "label"]]
    for name, m in (("text_manual", mt), ("image_manual", mi)):
        m.assign(fold=_folds(m)).to_csv(OUT / f"{name}.csv", index=False)
    for name, d in (("text", t), ("image", i)):
        print(name, pd.crosstab(d["label"], d["fold"], margins=True), sep="\n")


if __name__ == "__main__":
    main()
