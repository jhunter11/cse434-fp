"""Draw detected boxes on the 224-pixel encoder view, with class labels and optional relation weights.

The view is exactly what the frozen encoder saw (Resize 256, CenterCrop 224, before
normalization). Boxes come from ``detections.json`` written by ``extract_regions.py``.
The page is for checking alignment and for figures. It contains Flickr photos, so
keep it out of public folders.

Example:
    python scripts/draw_regions.py --manifest data/flickr8k.jsonl \
        --detections outputs/region-study/cache/detections.json --count 12 --output outputs/region-study/boxes.png
"""

import argparse
import json
from pathlib import Path

from captionbench.data import load_manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--detections", required=True)
    parser.add_argument("--image-ids", help="JSON list of image IDs; default: the first --count IDs")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--captions", nargs="*", default=[], help="Prediction JSONL files to print under each view")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    from PIL import Image, ImageDraw
    from torchvision import transforms

    view = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
    detections = json.loads(Path(args.detections).read_text(encoding="utf-8"))
    by_id = {row["image_id"]: row for row in load_manifest(args.manifest)}
    ids = (json.loads(Path(args.image_ids).read_text(encoding="utf-8")) if args.image_ids
           else sorted(detections))[:args.count]
    captions = {}
    for path in args.captions:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                captions.setdefault(row["image_id"], []).append(f"{row['model']}: {row['caption']}")
    columns = 4
    tile_w, tile_h = 224, 224 + 14 * (1 + len(args.captions))
    rows = (len(ids) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_w, rows * tile_h), "white")
    palette = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#9a6324"]
    for index, image_id in enumerate(ids):
        with Image.open(by_id[image_id]["image_path"]) as image:
            tile = view(image.convert("RGB"))
        draw = ImageDraw.Draw(tile)
        item = detections[image_id]
        for box_index, (box, label, score) in enumerate(zip(item["boxes"], item["labels"], item["scores"])):
            color = palette[box_index % len(palette)]
            x1, y1, x2, y2 = (value * 224 for value in box)
            draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
            draw.text((x1 + 2, y1 + 1), f"{label} {score:.2f}", fill=color)
        x, y = (index % columns) * tile_w, (index // columns) * tile_h
        sheet.paste(tile, (x, y))
        text = ImageDraw.Draw(sheet)
        text.text((x + 2, y + 225), image_id[:30], fill="black")
        for line_index, line in enumerate(captions.get(image_id, [])):
            text.text((x + 2, y + 239 + 14 * line_index), line[:40], fill="black")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
