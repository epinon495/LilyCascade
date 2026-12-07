"""Write YOLO lily labels from the rectangles in a CVAT "images 1.1" XML.

    python data/cvat_boxes_to_yolo.py datasets/test_holdout/annotations/annotations.xml datasets/test_holdout/labels

One labels/<photo>.txt per image (empty file = no lily), each line
"0 cx cy w h" normalised to the photo size. Tip points in the same XML are
read separately by lilycascade/scoring.read_cvat_points.
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def main(xml_path, out_dir, label="lily"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for image in ET.parse(xml_path).getroot().findall("image"):
        w, h = float(image.get("width")), float(image.get("height"))
        lines = []
        for box in image.findall("box"):
            if box.get("label") != label:
                continue
            x0, y0, x1, y1 = (float(box.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
            lines.append(f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} "
                         f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}")
        (out / (Path(image.get("name")).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        count += len(lines)
    print(f"Wrote {count} lily boxes to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
