from ultralytics import YOLO

def train_model(data_yaml, results_dir, run_name, epochs, batch):
    model = YOLO("yolov8n.pt")
    model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch,
        imgsz=640,
        project=results_dir,
        name=run_name,
        exist_ok=True
    )
