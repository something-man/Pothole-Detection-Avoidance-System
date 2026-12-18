import os
import random
import shutil
import xml.etree.ElementTree as ET

# --------------------------------------------------
# PATHS
# --------------------------------------------------

SOURCE_DIR = r"C:\Users\sharu\Downloads\archive\annotated-images"
PROJECT_DIR = os.getcwd()
DATASET_DIR = os.path.join(PROJECT_DIR, "dataset")

# Reproducible split
random.seed(42)

# --------------------------------------------------
# CREATE YOLO FOLDERS
# --------------------------------------------------

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(DATASET_DIR, "images", split), exist_ok=True)
    os.makedirs(os.path.join(DATASET_DIR, "labels", split), exist_ok=True)

# --------------------------------------------------
# FIND ALL XML FILES
# --------------------------------------------------

xml_files = [
    f for f in os.listdir(SOURCE_DIR)
    if f.lower().endswith(".xml")
]

print(f"Found {len(xml_files)} XML annotation files.")

random.shuffle(xml_files)

# 80% train, 10% validation, 10% test
total = len(xml_files)

train_end = int(total * 0.80)
val_end = int(total * 0.90)

splits = {
    "train": xml_files[:train_end],
    "val": xml_files[train_end:val_end],
    "test": xml_files[val_end:]
}

# --------------------------------------------------
# CONVERT XML → YOLO TXT
# --------------------------------------------------

for split, files in splits.items():

    print(f"\nProcessing {split}: {len(files)} images")

    for xml_file in files:

        xml_path = os.path.join(SOURCE_DIR, xml_file)

        tree = ET.parse(xml_path)
        root = tree.getroot()

        # Image filename
        filename = root.findtext("filename")

        if not filename:
            print(f"Skipping {xml_file}: no filename")
            continue

        image_path = os.path.join(SOURCE_DIR, filename)

        if not os.path.exists(image_path):
            print(f"Skipping {xml_file}: image not found")
            continue

        # Image dimensions
        size = root.find("size")

        image_width = int(size.findtext("width"))
        image_height = int(size.findtext("height"))

        yolo_annotations = []

        # Process every annotated object
        for obj in root.findall("object"):

            bbox = obj.find("bndbox")

            xmin = float(bbox.findtext("xmin"))
            ymin = float(bbox.findtext("ymin"))
            xmax = float(bbox.findtext("xmax"))
            ymax = float(bbox.findtext("ymax"))

            # Convert Pascal VOC → YOLO
            x_center = ((xmin + xmax) / 2) / image_width
            y_center = ((ymin + ymax) / 2) / image_height

            width = (xmax - xmin) / image_width
            height = (ymax - ymin) / image_height

            # Class 0 = pothole
            yolo_annotations.append(
                f"0 {x_center:.6f} {y_center:.6f} "
                f"{width:.6f} {height:.6f}"
            )

        # Skip images with no annotations
        if not yolo_annotations:
            print(f"Skipping empty annotation: {xml_file}")
            continue

        # Copy image
        destination_image = os.path.join(
            DATASET_DIR,
            "images",
            split,
            filename
        )

        shutil.copy2(image_path, destination_image)

        # Create YOLO label
        label_filename = os.path.splitext(filename)[0] + ".txt"

        label_path = os.path.join(
            DATASET_DIR,
            "labels",
            split,
            label_filename
        )

        with open(label_path, "w") as f:
            f.write("\n".join(yolo_annotations))

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("\n===================================")
print("DATASET PREPARATION COMPLETE")
print("===================================")

for split in ["train", "val", "test"]:

    image_dir = os.path.join(DATASET_DIR, "images", split)
    label_dir = os.path.join(DATASET_DIR, "labels", split)

    image_count = len(os.listdir(image_dir))
    label_count = len(os.listdir(label_dir))

    print(
        f"{split.upper():5} : "
        f"{image_count} images | "
        f"{label_count} labels"
    )