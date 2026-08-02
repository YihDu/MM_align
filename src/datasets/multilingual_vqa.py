from __future__ import annotations

import base64
import glob
import json
import re
from io import BytesIO
from pathlib import Path

from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset


PROMPTS = {
    "en": "Please determine if the following description accurately describes the content of the image. Description: {caption}",
    "zh": "请判断以下描述是否准确描述了图像内容。描述：{caption}",
    "ar": "الرجاء تحديد ما إذا كان الوصف التالي يصف بدقة محتوى الصورة. وصف: {caption}",
    "es": "Determine si la siguiente descripción describe con precisión el contenido de la imagen. Descripción: {caption}",
    "hi": "कृपया निर्धारित करें कि निम्नलिखित विवरण छवि की सामग्री का सटीक वर्णन करता है या नहीं। विवरण: {caption}",
    "ru": "Пожалуйста, определите, точно ли следующее описание описывает содержимое изображения. Описание: {caption}",
    "th": "โปรดระบุว่าคำอธิบายต่อไปนี้อธิบายเนื้อหาของภาพอย่างแม่นยำหรือไม่ คำอธิบาย: {caption}",
    "sw": "Tafadhali thibitisha kama maelezo yanayofuata yanaeleza kwa ukweli yaliyomo wa picha. Maelezo: {caption}",
    "de": "Bitte bestimmen Sie, ob die folgende Beschreibung den Inhalt des Bildes genau beschreibt. Beschreibung: {caption}",
    "fr": "Veuillez déterminer si la description suivante décrit avec précision le contenu de l'image. Description : {caption}",
    "ja": "以下の説明が画像の内容を正確に説明しているかどうかを判断してください。説明：{caption}",
    "ko": "다음 설명이 이미지 내용을 정확하게 설명하는지 판단하십시오. 설명: {caption}",
}

LANG_CODE_MAP = {
    "zho_Hans": "zh", "zho_Hant": "zh", "eng_Latn": "en", "fra_Latn": "fr",
    "deu_Latn": "de", "spa_Latn": "es", "jpn_Jpan": "ja", "kor_Hang": "ko",
    "rus_Cyrl": "ru", "arb_Arab": "ar", "hin_Deva": "hi", "tha_Thai": "th",
    "swh_Latn": "sw",
}


def _decode_image(encoded: str | None) -> Image.Image:
    if not encoded:
        return Image.new("RGB", (224, 224), "black")
    return Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB")


class JSONLParallelDataset(Dataset):
    def __init__(self, path, languages, schema="pm4bench"):
        self.schema = schema
        self.languages = set(languages)
        with Path(path).open("r", encoding="utf-8") as handle:
            self.rows = [json.loads(line) for line in handle if line.strip()]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if self.schema == "pm4bench":
            encoded = (row.get("images_base64") or [None])[0]
            tasks = {lang: details for lang, details in row.get("tasks", {}).items() if lang in self.languages}
            return {"qid": str(row.get("qid", index)), "image": _decode_image(encoded), "tasks": tasks}
        questions = {lang: text for lang, text in row.get("questions", {}).items() if lang in self.languages}
        tasks = {lang: {"prompt_text": text} for lang, text in questions.items()}
        return {"qid": str(row.get("image_id", index)), "image": _decode_image(row.get("image")), "tasks": tasks}


def _parse_caption_language(filename: str):
    stem = Path(filename).stem
    suffix = stem.removeprefix("captions_val2017_").removesuffix("_subset")
    return LANG_CODE_MAP.get(suffix, suffix if re.fullmatch(r"[a-z]{2}", suffix) else None)


class MultilingualCOCOCaptionDataset(Dataset):
    def __init__(self, data_path, split, multilingual_caption_dir, languages):
        self.root = Path(data_path)
        self.split = split
        self.languages = set(languages)
        self.coco = COCO(str(self.root / "annotations" / f"captions_{split}.json"))
        self.by_image: dict[int, dict[str, list[str]]] = {}
        for annotation in self.coco.dataset.get("annotations", []):
            self.by_image.setdefault(annotation["image_id"], {}).setdefault("en", []).append(annotation["caption"])
        caption_dir = Path(multilingual_caption_dir)
        if caption_dir.exists():
            for path in sorted(caption_dir.glob("*.json")):
                language = _parse_caption_language(path.name)
                if language not in self.languages:
                    continue
                with path.open("r", encoding="utf-8") as handle:
                    content = json.load(handle)
                for annotation in content.get("annotations", []):
                    caption = annotation.get("caption") or annotation.get("caption_en_origin")
                    if caption:
                        self.by_image.setdefault(annotation["image_id"], {}).setdefault(language, []).append(caption)
        self.image_ids = sorted(
            image_id for image_id, captions in self.by_image.items()
            if "en" in captions and any(lang != "en" for lang in captions if lang in self.languages)
        )

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image_info = self.coco.loadImgs(image_id)[0]
        image = Image.open(self.root / self.split / image_info["file_name"]).convert("RGB")
        tasks = {}
        for language, captions in self.by_image[image_id].items():
            if language in self.languages and captions:
                template = PROMPTS.get(language, PROMPTS["en"])
                tasks[language] = {"prompt_text": template.format(caption=". ".join(captions))}
        return {"qid": str(image_id), "image": image, "tasks": tasks}


class MultilingualPOPEDataset(Dataset):
    def __init__(self, root, languages):
        root = Path(root)
        aligned: dict[str, dict] = {}
        for language in languages:
            matches = sorted(glob.glob(str(root / "Multilingual_POPE" / language / "*coco*random*")))
            if not matches:
                continue
            path = Path(matches[0])
            try:
                rows = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(rows, dict):
                    rows = [rows]
            except json.JSONDecodeError:
                rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
            for row in rows:
                qid = str(row.get("question_id", row.get("image")))
                aligned.setdefault(qid, {"image_file": row["image"], "tasks": {}})
                aligned[qid]["tasks"][language] = {"prompt_text": row["text"]}
        self.root = root / "COCO" / "val2014"
        self.rows = [(qid, row) for qid, row in sorted(aligned.items()) if "en" in row["tasks"]]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        qid, row = self.rows[index]
        image = Image.open(self.root / row["image_file"]).convert("RGB")
        return {"qid": qid, "image": image, "tasks": row["tasks"]}


def build_hidden_state_dataset(config: dict):
    name = config["name"].lower()
    languages = config["languages"]
    if name == "coco":
        return MultilingualCOCOCaptionDataset(
            config["data_path"], config.get("split", "val2017"),
            config["multilingual_caption_dir"], languages,
        )
    if name == "pm4bench":
        return JSONLParallelDataset(config["data_path"], languages, "pm4bench")
    if name.lower() == "xgqa":
        return JSONLParallelDataset(config["data_path"], languages, "xgqa")
    if name == "pope":
        return MultilingualPOPEDataset(config["data_path"], languages)
    raise ValueError(f"Unsupported hidden-state dataset: {name}")


def parallel_collate(batch):
    return {
        "qids": [item["qid"] for item in batch],
        "images": [item["image"] for item in batch],
        "tasks": [item["tasks"] for item in batch],
    }

