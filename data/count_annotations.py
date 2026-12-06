"""Count labelled photos and points in every CVAT XML file.

    python data/count_annotations.py

A quick sanity check after exporting new labels from CVAT.
"""
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

ANNOTATIONS = Path(__file__).resolve().parents[1] / "datasets" / "annotations"

for xml_file in sorted(ANNOTATIONS.rglob("*.xml")):
    images = ET.parse(xml_file).getroot().findall("image")
    counts = Counter()
    for image in images:
        for shape in image.findall("points"):
            counts[shape.get("label")] += len(shape.get("points").split(";"))
    labels = ", ".join(f"{n} {label}" for label, n in sorted(counts.items())) or "no points"
    print(f"{xml_file.relative_to(ANNOTATIONS)}: {len(images)} photos, {labels}")
