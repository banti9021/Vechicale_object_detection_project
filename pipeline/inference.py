import os
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "working",
    "training_results",
    "yolov8n_augmented",
    "weights",
    "best.pt"
)

model = YOLO(MODEL_PATH)


def predict_image(img_path, project_name="outputs"):
    results = model.predict(
        source=img_path,
        save=True,
        project=project_name,
        name="predict",
        exist_ok=True,
        conf=0.4
    )

    # ✅ YOLO v8 actual save directory
    save_dir = results[0].save_dir

    output_img_path = os.path.join(
        save_dir,
        os.path.basename(img_path)
    )

    return output_img_path
