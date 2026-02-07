import os
import shutil
import yaml
import glob
import random

from tqdm import tqdm
from ultralytics import YOLO
from IPython.display import Image, display


# =========================
# CONFIGURATION
# =========================
'''INPUT_DIR = r'E:\object_detection\ai_customer_intelligence\data\archive (13)'
WORKING_DIR =r'/E:\object_detection\ai_customer_intelligence\models/working/yolo_dataset'
IMG_SIZE = 416

RESULTS_DIR = r'/E:\object_detection\ai_customer_intelligence\models/working/training_results'
RUN_NAME = 'yolov8n_augmented'''
# =========================
# CONFIGURATION (FIXED)
# =========================
INPUT_DIR = r"E:\object_detection\ai_customer_intelligence\data\archive (13)"

WORKING_DIR = r"E:\object_detection\ai_customer_intelligence\models\working\yolo_dataset"

RESULTS_DIR = r"E:\object_detection\ai_customer_intelligence\models\working\training_results"

IMG_SIZE = 416
RUN_NAME = "yolov8n_augmented"



# =========================
# CLEAN & CREATE DIRS
# =========================
if os.path.exists(WORKING_DIR):
    shutil.rmtree(WORKING_DIR)

for split in ['train', 'valid', 'test']:
    os.makedirs(f"{WORKING_DIR}/images/{split}", exist_ok=True)
    os.makedirs(f"{WORKING_DIR}/labels/{split}", exist_ok=True)

print("🚀 Starting Dataset Conversion (Keras -> YOLO)")


# =========================
# DATASET CONVERSION
# =========================
def convert_keras_to_yolo(split_name):
    source_folder = os.path.join(INPUT_DIR, split_name)
    annotation_file = os.path.join(source_folder, '_annotations.txt')

    if not os.path.exists(annotation_file):
        return 0

    with open(annotation_file, 'r') as f:
        lines = f.readlines()

    processed = 0

    for line in tqdm(lines, desc=f"Processing {split_name}"):
        parts = line.strip().split()
        if not parts:
            continue

        img_filename = os.path.basename(parts[0])

        src_img = os.path.join(source_folder, img_filename)
        dst_img = os.path.join(WORKING_DIR, 'images', split_name, img_filename)
        dst_lbl = os.path.join(
            WORKING_DIR, 'labels', split_name,
            os.path.splitext(img_filename)[0] + '.txt'
        )

        if not os.path.exists(src_img):
            continue

        shutil.copy(src_img, dst_img)
        processed += 1

        with open(dst_lbl, 'w') as f_out:
            for box in parts[1:]:
                try:
                    xmin, ymin, xmax, ymax, class_id = map(int, box.split(',')[:5])

                    w = (xmax - xmin) / IMG_SIZE
                    h = (ymax - ymin) / IMG_SIZE
                    x_c = (xmin + (xmax - xmin) / 2) / IMG_SIZE
                    y_c = (ymin + (ymax - ymin) / 2) / IMG_SIZE

                    x_c = max(0, min(1, x_c))
                    y_c = max(0, min(1, y_c))
                    w = max(0, min(1, w))
                    h = max(0, min(1, h))

                    f_out.write(f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n")
                except:
                    pass

    return processed


train_c = convert_keras_to_yolo('train')
valid_c = convert_keras_to_yolo('valid')
test_c = convert_keras_to_yolo('test')

print(f"✅ Conversion Done | Train: {train_c}, Val: {valid_c}, Test: {test_c}")


# =========================
# CREATE data.yaml
# =========================
data_yaml = {
    'path': WORKING_DIR,
    'train': 'images/train',
    'val': 'images/valid',
    'test': 'images/test',
    'nc': 5,
    'names': ['Ambulance', 'Bus', 'Car', 'Motorcycle', 'Truck']
}

with open(f"{WORKING_DIR}/data.yaml", 'w') as f:
    yaml.dump(data_yaml, f)

print("📄 data.yaml created")


# =========================
# TRAIN YOLOv8
# =========================
model = YOLO('yolov8n.pt')

print("🚀 Starting Training")

model.train(
    data=f"{WORKING_DIR}/data.yaml",
    epochs=3,
    patience=30,
    imgsz=640,
    batch=16,
    project=RESULTS_DIR,
    name=RUN_NAME,
    exist_ok=True,
    pretrained=True,

    # Augmentations
    degrees=10.0,
    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    mosaic=1.0,
    mixup=0.1,
    verbose=True
)


# =========================
# SHOW TRAINING RESULTS
# =========================
run_dir = f"{RESULTS_DIR}/{RUN_NAME}"

print("📈 Training Curves")
display(Image(filename=f"{run_dir}/results.png"))

conf_mat = f"{run_dir}/confusion_matrix.png"
if os.path.exists(conf_mat):
    print("🧩 Confusion Matrix")
    display(Image(filename=conf_mat))


# =========================
# INFERENCE ON TEST IMAGES
# =========================
best_model = YOLO(f"{run_dir}/weights/best.pt")

test_images = glob.glob(f"{WORKING_DIR}/images/test/*.jpg")
sample_images = random.sample(test_images, min(3, len(test_images)))

for img_path in sample_images:
    print(f"🔍 Predicting: {os.path.basename(img_path)}")

    best_model.predict(
        source=img_path,
        imgsz=640,
        conf=0.4,
        save=True,
        project='/object/working/inference',
        name='demo',
        exist_ok=True
    )

    out_img = r"/E:\object_detection\ai_customer_intelligence\models/working/inference/demo/{os.path.basename(img_path)}"
    display(Image(filename=out_img))
