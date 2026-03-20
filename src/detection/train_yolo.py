from ultralytics import YOLO

def train_yolo():

    model = YOLO("yolov8n.pt")

    model.train(
        data="yolo_dataset/data.yaml",
        epochs=20,
        imgsz=640,
        batch=8,
        project="runs",
        name="yolov8_baseline"
    )

    print("YOLO training finished")