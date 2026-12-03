"""Create unreviewed model suggestions in out/, without freezing test labels."""
import base64
import argparse
import json
import os
import xml.etree.ElementTree as ET

from core import ROOT, WIDTH, HEIGHT, Box, box_errors, image_path, split_names, write_text, xml_text

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "out" / "yolo-config"))
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", choices=("test", "round0"), nargs="?", default="test")
    args = parser.parse_args()
    from al import batch_names
    names = batch_names(args.batch)
    weight = ROOT / "out" / "weights" / "yolo26s.pt"
    weight.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weight))
    mapping = {0: "pedestrian", 2: "car", 7: "truck"}
    labels, frames = {}, []
    for name in names:
        result = model.predict(str(image_path(name)), classes=list(mapping),
                               conf=0.25, imgsz=960, device="cpu", verbose=False)[0]
        boxes = []
        for x1, y1, x2, y2, score, cls in result.boxes.data.cpu().tolist():
            box = Box(mapping[int(cls)], round(max(0, x1), 2), round(max(0, y1), 2),
                      round(min(WIDTH, x2), 2), round(min(HEIGHT, y2), 2), score)
            if not box_errors(boxes + [box]):
                boxes.append(box)
        labels[name] = boxes
        frames.append(dict(name=name, width=WIDTH, height=HEIGHT, reviewed=False,
                           image="data:image/jpeg;base64," + base64.b64encode(image_path(name).read_bytes()).decode(),
                           boxes=[dict(zip(("label", "x1", "y1", "x2", "y2"), b[:5])) for b in boxes]))
        print(f"{name}: {len(boxes)} boxes", flush=True)
    xml = ET.fromstring(xml_text(labels))
    for image in xml.findall("image"):
        image.set("reviewed", "0")
    write_text(ROOT / f"out/label/{args.batch}_prelabels.xml", ET.tostring(xml, encoding="unicode"))
    payload = json.dumps(dict(batch=args.batch, classes=["car", "truck", "pedestrian"], frames=frames)).replace("</", "<\\/")
    template = (ROOT / "tools/editor.html").read_text(encoding="utf-8")
    write_text(ROOT / f"out/label/{args.batch}_prelabel.html", template.replace("/*__DAY19_DATA__*/null", payload))
    assert len(frames) == len(names)
    assert all(not f["reviewed"] for f in frames)
    print(f"Done: {len(frames)} images, {sum(map(len, labels.values()))} boxes; all unreviewed.")


if __name__ == "__main__":
    main()
