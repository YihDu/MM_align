from __future__ import annotations

from pathlib import Path
from typing import Callable

from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset


def create_object_filter(
    max_annotations: int,
    area_min: float,
    area_max: float,
    require_unique_category: bool = True,
) -> Callable[[list[dict]], bool]:
    def predicate(annotations: list[dict]) -> bool:
        if not annotations or len(annotations) > max_annotations:
            return False
        groups: dict[int, list[dict]] = {}
        for annotation in annotations:
            groups.setdefault(annotation["category_id"], []).append(annotation)
        return any(
            (not require_unique_category or len(group) == 1)
            and area_min < group[0].get("area", 0) < area_max
            for group in groups.values()
        )
    return predicate


class COCOObjectCaptionDataset(Dataset):
    def __init__(self, data_dir, split, instances, captions, filter_fn=None, limit=None):
        self.data_dir = Path(data_dir)
        self.split = split
        self.instances = COCO(str(self.data_dir / instances))
        self.captions = COCO(str(self.data_dir / captions))
        image_ids = []
        for image_id in self.instances.getImgIds():
            annotations = self.instances.loadAnns(self.instances.getAnnIds(imgIds=image_id))
            if not self.captions.getAnnIds(imgIds=image_id):
                continue
            if filter_fn is None or filter_fn(annotations):
                image_ids.append(image_id)
        self.image_ids = sorted(image_ids)
        if limit is not None and limit > 0:
            self.image_ids = self.image_ids[:limit]

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        image_info = self.instances.loadImgs(image_id)[0]
        image = Image.open(self.data_dir / self.split / image_info["file_name"]).convert("RGB")
        annotations = self.instances.loadAnns(self.instances.getAnnIds(imgIds=image_id))
        for annotation in annotations:
            annotation["category_name"] = self.instances.loadCats(annotation["category_id"])[0]["name"].lower()
        caption_rows = self.captions.loadAnns(self.captions.getAnnIds(imgIds=image_id))
        return {
            "image_id": image_id,
            "image": image,
            "annotations": annotations,
            "class_names": sorted({row["category_name"] for row in annotations}),
            "captions": [row["caption"] for row in caption_rows],
        }

