import os, shutil, yaml
from tqdm import tqdm

IMG_SIZE = 416

def convert_keras_to_yolo(INPUT_DIR, WORKING_DIR, split):
    src = os.path.join(INPUT_DIR, split)
    ann = os.path.join(src, "_annotations.txt")

    if not os.path.exists(ann):
        return 0

    with open(ann) as f:
        lines = f.readlines()

    count = 0
    for line in tqdm(lines, desc=f"Converting {split}"):
        parts = line.strip().split()
        img = parts[0]
        shutil.copy(os.path.join(src, img),
                    os.path.join(WORKING_DIR, "images", split, img))

        label_file = os.path.join(
            WORKING_DIR, "labels", split, img.replace(".jpg", ".txt")
        )

        with open(label_file, "w") as lf:
            for box in parts[1:]:
                xmin, ymin, xmax, ymax, cid = map(int, box.split(",")[:5])
                xc = ((xmin + xmax) / 2) / IMG_SIZE
                yc = ((ymin + ymax) / 2) / IMG_SIZE
                w = (xmax - xmin) / IMG_SIZE
                h = (ymax - ymin) / IMG_SIZE
                lf.write(f"{cid} {xc} {yc} {w} {h}\n")

        count += 1
    return count
