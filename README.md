# Chest X-ray Pneumonia Detection

Graduation project (Zewail City of Science and Technology): a full-stack medical AI system that detects pneumonia in chest X-rays, combining object detection, classification, explainability, and nature-inspired hyperparameter optimization.

## Review the project

This academic team project explores detecting and classifying pneumonia-related findings in chest X-rays. The Python repository contains the model code and the linked team repository contains the application. It is an academic prototype without clinical validation.

Start with `src/dataset.py` and `src/preprocessing.py` for DICOM preparation, `src/train.py` for the training entry point, and `src/evaluation.py` for model-specific evaluation. The application entry point is `main.py`. Configure the data and weights paths for your machine and obtain the dataset and any checkpoint under their applicable terms. The source code and the presence of a metric function do not establish a measured result. Use experimental output and the split and checkpoint details to support any comparison you report.

## What it does

- Integrates 6 deep learning models across two modes: detection (YOLO, Faster R-CNN, RetinaNet - bounding-box localization) and classification (ResNet50, DenseNet121, EfficientNet-B0 - probability scoring)
- Unified inference pipeline serving both model families through one interface
- Grad-CAM explainability for classification models, so predictions are visually interpretable
- Nature-inspired optimization (PSO, GWO, SA) tuning hyperparameters across all 6 architectures

## Data

Trained on the RSNA Pneumonia Detection dataset: 12,000 DICOM chest X-ray images.

## This repository

This repo holds the model/backend side: training, inference pipeline, and optimization code (`main.py`, `src/`).

The full team build, including the Angular web app front end, lives in the team repository: [Graduation_project_Fully_team_2026](https://github.com/202201638/Graduation_project_Fully_team_2026). Built with my graduation team at Zewail City; I led the team and this model system.

## Setup

```bash
pip install -r requirements.txt
python main.py
```

---

Built by [Moamen Elsharkawy](https://www.linkedin.com/in/moamen--elsharkawy/), AI Automation Engineer. More builds: [portfolio](https://www.notion.so/Moamen-Elsharkawy-AI-Automation-Specialist-c201df9dd81482998591011f978b1bda) | [GitHub profile](https://github.com/Moamen-Elsharkawy)
