import yaml
from pipeline.data_conversation import convert_keras_to_yolo
from pipeline.training import train_model

# ✅ FIXED PATH
with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

INPUT = cfg["paths"]["input_dir"]
WORK = cfg["paths"]["working_dir"]

# Create folder structure
for split in ["train", "valid", "test"]:
    convert_keras_to_yolo(INPUT, WORK, split)

train_model(
    data_yaml=f"{WORK}/data.yaml",
    results_dir=cfg["paths"]["results_dir"],
    run_name=cfg["training"]["run_name"],
    epochs=cfg["training"]["epochs"],
    batch=cfg["training"]["batch"]
)
