from src.dataset import explore_dataset
from src.preprocessing import convert_dicom_to_png
from src.visualization import show_pneumonia_example
from src.yolo_dataset import build_yolo_dataset
from src.yolo_visualization import show_yolo_samples

from src.detection.train_yolo import train_yolo
from src.detection.train_fasterrcnn import train_fasterrcnn
from src.detection.train_retinanet import train_retinanet

from src.classification.train_resnet import train_resnet
from src.classification.train_densenet import train_densenet
from src.classification.train_efficientnet import train_efficientnet

"""
Practical suggestion for you
Run once to prepare data (already done):
RUN_CONVERSION = True
RUN_BUILD_DATASET = True
Then set both back to False.
Then one model per run:
For YOLOv8:
RUN_YOLO = True (others False) → python main.py
For Faster R-CNN:
RUN_FASTER_RCNN = True only → run.
For RetinaNet:
RUN_RETINANET = True only → run.
For classifiers:
RUN_RESNET = True only → run.
RUN_DENSENET = True only → run.
RUN_EFFICIENTNET = True only → run.
"""

# phase 1
RUN_CONVERSION = False
RUN_VISUALIZATION_PNG = False

# phase 2
RUN_BUILD_DATASET = False
RUN_VISUALIZE_YOLO = False

# phase 3
RUN_YOLO = False
RUN_FASTER_RCNN = False
RUN_RETINANET = False
RUN_RESNET = False
RUN_DENSENET = False
RUN_EFFICIENTNET = False

if __name__ == "__main__":
    
    df = explore_dataset()

    ################# phase 1
    if RUN_CONVERSION:
        convert_dicom_to_png()

    if RUN_VISUALIZATION_PNG:
        show_pneumonia_example(df)
    ################# phase 2
    if RUN_BUILD_DATASET:
        build_yolo_dataset(df)

    if RUN_VISUALIZE_YOLO:
        show_yolo_samples()
    ################# phase 3
    if RUN_YOLO:
        train_yolo()

    if RUN_FASTER_RCNN:
        train_fasterrcnn()

    if RUN_RETINANET:
        train_retinanet()

    if RUN_RESNET:
        train_resnet()

    if RUN_DENSENET:
        train_densenet()

    if RUN_EFFICIENTNET:
        train_efficientnet()

