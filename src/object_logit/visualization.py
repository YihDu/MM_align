from pathlib import Path

from PIL import ImageDraw


def save_patch_debug(image, annotations, patch_mapping, grid_height, grid_width, output_path):
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas, "RGBA")
    patch_width, patch_height = canvas.width / grid_width, canvas.height / grid_height
    for patch_index in patch_mapping:
        row, column = divmod(patch_index, grid_width)
        box = [column * patch_width, row * patch_height, (column + 1) * patch_width, (row + 1) * patch_height]
        draw.rectangle(box, fill=(0, 200, 80, 55), outline=(0, 160, 60, 180))
    for annotation in annotations:
        x, y, width, height = annotation["bbox"]
        draw.rectangle([x, y, x + width, y + height], outline=(30, 90, 255, 255), width=3)
        draw.text((x, max(0, y - 14)), annotation.get("category_name", "object"), fill=(30, 90, 255, 255))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)

