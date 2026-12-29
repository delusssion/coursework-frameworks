"""Синтетические тексты для RuSentiTweet.

python -m src.synth_text generate   # Qwen3-8B (MLX, 4 бита): новые твиты + обратный перевод ru→en→ru
python -m src.synth_text augment    # опечатки, удаление и перестановка слов (не больше четверти)
python -m src.synth_text finalize   # отбор -> data/enriched/synthetic/texts.csv

Примеры-образцы одного запроса берутся из одного фолда и не из валидации; их id пишутся
в source_ids, поэтому train.py может исключить синтетику, связанную с проверочным фолдом.
"""
from __future__ import annotations

import copy
import json
import random
import re
import sys
import time

import pandas as pd

from src.splits import K, ROOT, SEED, normalize

SYN = ROOT / "data" / "enriched" / "synthetic"
RAW = SYN / "texts_raw.jsonl"
MODEL = "mlx-community/Qwen3-8B-4bit"
TARGET = 3000
PER_CELL = {"generate": 108, "backtranslate": 32, "augment": 26}   # на класс и фолд, с запасом
LABELS = ["negative", "neutral", "positive", "skip", "speech"]

RULES = {
    "negative": "автор выражает негативную эмоцию или оценку: жалоба, злость, грусть, усталость, сарказм, скука по кому-то",
    "neutral": "эмоции и оценки нет: факт, вопрос, новость, совет, короткий ответ, бытовое сообщение",
    "positive": "автор выражает положительную эмоцию или оценку: радость, восхищение, симпатия, хороший опыт",
    "skip": "тональность определить нельзя: обрывок без контекста, непонятная шутка, цитата или строчка, реклама, набор слов",
    "speech": "главное в сообщении — речевой этикет: благодарность, приветствие, поздравление, пожелание, извинение, прощание",
}
TOPICS = ["учёба и экзамены", "работа и начальник", "погода", "сериалы и кино", "музыка и концерты", "еда и готовка",
          "транспорт и пробки", "друзья", "семья", "отношения", "домашние животные", "игры", "спорт", "здоровье и сон",
          "покупки и доставка", "соцсети и мемы", "книги", "путешествия", "ремонт и быт", "праздники", "аниме и k-pop",
          "деньги", "новости города", "техника и телефон", "планы на выходные"]
GEN = """Ниже реальные русские твиты класса «{label}» ({rule}).
{shots}

Для каждого из них напиши один новый твит того же класса: похожая интонация, длина и манера, но другая ситуация и другие слова{topic}.
Требования: естественная живая речь, законченный понятный смысл, без нелепых сочетаний слов, без пояснений. Не копируй исходные твиты.
Выведи ровно {n} строк, по одному новому твиту в строке, без нумерации и кавычек."""
GEN_SKIP = """Ниже реальные русские твиты, у которых нельзя определить тональность: вырванные из контекста обрывки фраз, строчки и цитаты, реклама и розыгрыши, непонятные шутки, ответы незнакомому собеседнику.
{shots}

Для каждого из них напиши один новый твит такого же типа, но с другим содержанием{topic}. Эмоций и оценок в нём быть не должно, смысл без контекста неясен.
Пиши только по-русски. Не копируй исходные твиты. Выведи ровно {n} строк, по одному твиту в строке, без нумерации и кавычек."""
CHECK = """Определи класс твита. Классы:
{rules}
Если это бессмыслица или неестественная для русского языка фраза, ответь bad.
Твит: {t}
Ответь одним словом: negative, neutral, positive, skip, speech или bad."""
TO_EN = "Translate this Russian tweet into natural English. Keep tone, slang and emoji. Output only the translation.\n\n{t}"
TO_RU = "Переведи твит на разговорный русский язык, сохрани тон и эмодзи. Выведи только перевод.\n\n{t}"


def pool():
    d = pd.read_csv(ROOT / "data/splits/text_real.csv", dtype={"id": str, "fold": str})
    return d[(d["fold"] != "test") & (d["val"] == 0)]


def clean(s):
    s = re.sub(r"https?://\S+|@\w+", "", s)
    s = re.sub(r"^\s*(?:\d+[.)]|[-•*—])\s*", "", s)
    return re.sub(r"\s+", " ", s).strip().strip('"«»').strip()


def is_russian(s):
    let = re.findall(r"[^\W\d_]", clean(s))
    return bool(let) and sum(c.lower() in "абвгдеёжзийклмнопрстуфхцчшщъыьэюя" for c in let) / len(let) > 0.9 and not re.search("[үөҮӨіїєґ]", s) \
        and not re.search(r"(?i)\b(байна|гэж|дээ|хүн|чинь|энэ|одоо|юм|биш)\b", s)


def write(rows):
    SYN.mkdir(parents=True, exist_ok=True)
    with RAW.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def done(method):
    if not RAW.exists():
        return set()
    return {(r["label"], r["fold"]) for r in map(json.loads, RAW.open()) if r["method"] == method}


def generate():
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler
    model, tk = load(MODEL)
    d = pool()

    def ask(prompts, seed, temp=0.75, mt=320):
        mx.random.seed(seed)
        ids = [tk.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False) for p in prompts]
        return batch_generate(model, tk, ids, max_tokens=mt, sampler=make_sampler(temp=temp, top_p=0.95),
                              completion_batch_size=6, prefill_batch_size=2).texts

    for li, label in enumerate(LABELS):
        for f in range(K):
            cell = d[(d["label"] == label) & (d["fold"] == str(f))]
            rus = cell[cell["text"].map(lambda t: is_russian(t) and len(normalize(t).split()) >= 3)]
            seed = SEED * 1000 + li * 10 + f
            rnd = random.Random(seed)
            t0 = time.time()
            if (label, f) not in done("generate"):
                meta, ps = [], []
                for _ in range(PER_CELL["generate"] // 6):
                    sh = rus.sample(6, random_state=rnd.randrange(10**6))
                    tp = rnd.choice(TOPICS) if rnd.random() < 0.5 else ""
                    shots = "\n".join("- " + clean(x) for x in sh["text"])
                    meta.append((list(sh["id"]), tp))
                    ps.append((GEN_SKIP if label == "skip" else GEN).format(label=label, rule=RULES[label], shots=shots, n=6,
                                                                            topic=f", по возможности на тему «{tp}»" if tp else ""))
                rows = [dict(text=clean(l), label=label, fold=f, method="generate", source_ids="|".join(m[0]), topic=m[1], seed=seed, model=MODEL)
                        for m, o in zip(meta, ask(ps, seed)) for l in o.splitlines() if clean(l)]
                write(rows)
            if (label, f) not in done("backtranslate"):
                n = PER_CELL["backtranslate"]
                src = rus
                sh = src.sample(n, replace=len(src) < n, random_state=seed)
                en = ask([TO_EN.format(t=clean(t)) for t in sh["text"]], seed, 0.7, 120)
                ru = ask([TO_RU.format(t=clean(t)) for t in en], seed + 1, 0.7, 120)
                write([dict(text=clean(r), label=label, fold=f, method="backtranslate", source_ids=i, en=clean(e), seed=seed, model=MODEL)
                       for i, e, r in zip(sh["id"], en, ru)])
            print(label, f, f"{time.time() - t0:.0f}s", flush=True)


def check():
    """Второй проход той же LLM: класс без подсказки + отметка бессмыслицы. Результат — checks.json."""
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.models.cache import make_prompt_cache
    model, tk = load(MODEL)
    p = SYN / "checks.json"
    got = json.loads(p.read_text()) if p.exists() else {}
    todo = sorted({r["text"] for r in map(json.loads, RAW.open())} - set(got))
    rules, t0 = "\n".join(f"- {k}: {v}" for k, v in RULES.items()), time.time()
    ids = [tk.apply_chat_template([{"role": "user", "content": CHECK.format(rules=rules, t=t)}], add_generation_prompt=True, enable_thinking=False) for t in todo]
    # инструкция у всех запросов общая: считаем её один раз и переиспользуем KV-кэш
    n = next(k for k, col in enumerate(zip(*ids)) if len(set(col)) > 1) if len(ids) > 1 else 0
    prefix = make_prompt_cache(model)
    if n:
        model(mx.array([ids[0][:n]]), cache=prefix)
        mx.eval([c.state for c in prefix])
    for i in range(0, len(todo), 64):
        part = [x[n:] for x in ids[i:i + 64]]
        out = batch_generate(model, tk, part, prompt_caches=[copy.deepcopy(prefix) for _ in part] if n else None,
                             max_tokens=4, completion_batch_size=8, prefill_batch_size=8).texts
        for t, o in zip(todo[i:i + 64], out):
            got[t] = o.strip().lower().split()[0].strip(".") if o.strip() else ""
        p.write_text(json.dumps(got, ensure_ascii=False))
        mx.clear_cache()
        print(i + 64, len(todo), f"{time.time() - t0:.0f}s", flush=True)


def augment():
    if done("augment"):
        return
    d, rows = pool(), []
    abc = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
    for li, label in enumerate(LABELS):
        for f in range(K):
            cell = d[(d["label"] == label) & (d["fold"] == str(f))]
            cell = cell[cell["text"].map(lambda t: len(normalize(t).split()) >= 4)]
            seed = SEED * 2000 + li * 10 + f
            rnd, n = random.Random(seed), PER_CELL["augment"]
            for k, r in enumerate(cell.sample(n, replace=len(cell) < n, random_state=seed).itertuples()):
                ws, op = clean(r.text).split(), ["typo", "delete", "swap"][k % 3]
                for _ in range(max(1, round(0.15 * len(ws)))):
                    i = rnd.randrange(len(ws))
                    if op == "delete" and len(ws) > 3:
                        ws.pop(i)
                    elif op == "swap" and i + 1 < len(ws):
                        ws[i], ws[i + 1] = ws[i + 1], ws[i]
                    elif len(ws[i]) > 2:
                        j = rnd.randrange(len(ws[i]))
                        ws[i] = ws[i][:j] + rnd.choice(abc) + ws[i][j + 1:]
                rows.append(dict(text=" ".join(ws), label=label, fold=f, method="augment", op=op, source_ids=r.id, seed=seed, model=""))
    write(rows)
    print("augment", len(rows))


def finalize():
    s = pd.DataFrame(map(json.loads, RAW.open()))
    real = pd.read_csv(ROOT / "data/raw/rusentitweet/rusentitweet_full.csv")["text"]
    man = pd.read_csv(ROOT / "data/enriched/real/texts_labeled.csv")["text"]
    cp = SYN / "checks.json"
    s["check"] = s["text"].map(json.loads(cp.read_text()) if cp.exists() else {}).fillna("")
    opposite = {("positive", "negative"), ("negative", "positive")}
    seen = set(real.map(normalize)) | set(man.map(normalize))
    why = []
    for r in s.itertuples():
        n = normalize(r.text)
        letters = re.findall(r"[^\W\d_]", r.text)
        cyr = sum("а" <= c.lower() <= "я" or c in "ёЁ" for c in letters) / max(1, len(letters))
        w = len(n.split())
        reason = ("повтор" if n in seen else "длина" if not 2 <= w <= 45 else "не русский" if cyr < 0.7
                  else "бессмыслица (LLM)" if r.check == "bad" and r.method != "augment"
                  else "противоположный класс (LLM)" if (r.label, r.check) in opposite and r.method != "augment"
                  else "метка в тексте" if re.search(r"\b(negative|neutral|positive|skip|speech)\b", r.text) else "")
        if not reason:
            seen.add(n)
        why.append(reason)
    s["reject"] = why
    print(pd.crosstab(s["reject"].replace("", "принято"), s["method"]))
    ok = s[s["reject"] == ""]
    ok = ok.assign(m=ok["check"] != ok["label"]).sort_values("m", kind="stable").drop(columns="m")   # сначала с подтверждённым классом
    parts, share = [], {"generate": 0.60, "backtranslate": 0.20, "augment": 0.20}
    per = TARGET // (len(LABELS) * K)
    for (_, _), g in ok.groupby(["label", "fold"]):
        take = [g[g["method"] == m].head(round(per * q)) for m, q in share.items()]
        t = pd.concat(take)
        rest = g[(g["method"] == "generate") & ~g.index.isin(t.index)].head(per - len(t))
        parts.append(pd.concat([t, rest]))
    o = pd.concat(parts)
    # нехватку в отдельных ячейках закрываем запасом подтверждённых сгенерированных текстов других ячеек, поровну
    spare = ok[(ok["method"] == "generate") & (ok["check"] == ok["label"]) & ~ok.index.isin(o.index)]
    spare = spare.assign(k=spare.groupby(["label", "fold"]).cumcount()).sort_values("k", kind="stable").drop(columns="k")
    print("запас:", len(spare), "добрано:", min(len(spare), max(0, TARGET - len(o))))
    o = pd.concat([o, spare.head(max(0, TARGET - len(o)))]).reset_index(drop=True)
    o.insert(0, "id", [f"st{i:05d}" for i in range(len(o))])
    o.drop(columns="reject").to_csv(SYN / "texts.csv", index=False)
    print("класс подтверждён LLM:", o[o["method"] != "augment"].assign(ok=lambda d: d["check"] == d["label"]).groupby("label")["ok"].mean().round(3).to_dict())
    print(len(o), pd.crosstab(o["label"], o["method"], margins=True), sep="\n")


if __name__ == "__main__":
    {"generate": generate, "check": check, "augment": augment, "finalize": finalize}[sys.argv[1]]()
