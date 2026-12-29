"""Файлы импорта в Label Studio (Scibox): у каждого разметчика свои задания со своими метками.

python -m src.labelstudio_export -> data/annotation/labelstudio/
Метки берутся из labels_*.csv как есть, до арбитража. Время разметки в исходных
файлах не фиксировалось, поэтому lead_time не заполняется.
"""
import base64
import json

import pandas as pd

from src.annotation_merge import ANN, items
from src.annotation_sheets import IMG_LABELS, REAL, TEXT_LABELS

OUT = ANN / "labelstudio"
WHO = {"A_shalygin": "Шалыгин", "B_sokolov": "Соколов"}


def config(kind, labels):
    obj = '<Text name="obj" value="$text"/>' if kind == "text" else '<Image name="obj" value="$image" maxWidth="500px"/>'
    ch = "\n".join(f'    <Choice value="{v}" hint="{h}"/>' for v, _, h in labels)
    return (f'<View>\n  {obj}\n  <Choices name="label" toName="obj" choice="single" required="true" showInline="true">\n{ch}\n'
            '  </Choices>\n  <Choices name="unsure" toName="obj" choice="single" showInline="true">\n'
            '    <Choice value="сомневаюсь"/>\n  </Choices>\n'
            '  <TextArea name="comment" toName="obj" placeholder="Комментарий" rows="2"/>\n</View>\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "config_texts.xml").write_text(config("text", TEXT_LABELS))
    (OUT / "config_images.xml").write_text(config("image", IMG_LABELS))
    it = items()
    for who, ru in WHO.items():
        lab = pd.read_csv(ANN / f"labels_{who}.csv", dtype=str, keep_default_na=False).set_index("item_id")
        for ds, kind in (("rusentitweet", "texts"), ("trashnet", "images")):
            tasks = []
            for r in it[it["dataset"] == ds].itertuples():
                l = lab.loc[r.item_id]
                res = [dict(from_name="label", to_name="obj", type="choices", value=dict(choices=[l["label"]]))]
                if l["unsure"] == "1":
                    res.append(dict(from_name="unsure", to_name="obj", type="choices", value=dict(choices=["сомневаюсь"])))
                if l["comment"]:
                    res.append(dict(from_name="comment", to_name="obj", type="textarea", value=dict(text=[l["comment"]])))
                data = dict(item_id=r.item_id, source=r.source, annotator=ru)
                if kind == "texts":
                    data["text"] = r.text
                else:
                    data["image"] = "data:image/jpeg;base64," + base64.b64encode((REAL / r.asset_id).read_bytes()).decode()
                tasks.append(dict(data=data, annotations=[dict(result=res)]))
            f = OUT / f"{ru}_{kind}.json"
            f.write_text(json.dumps(tasks, ensure_ascii=False))
            print(f.name, len(tasks), f"{f.stat().st_size / 1e6:.1f} МБ")


if __name__ == "__main__":
    main()
