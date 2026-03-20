import torch
import torchvision
import torch.nn as nn

from src.classification.data import create_classification_dataloaders
from src.classification.train_utils import train_classifier


def train_efficientnet(epochs: int = 3, lr: float = 1e-4, batch_size: int = 4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = torchvision.models.efficientnet_b0(pretrained=True)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)

    train_loader, val_loader = create_classification_dataloaders(
        batch_size=batch_size
    )

    acc, f1, auc = train_classifier(
        model, train_loader, val_loader, device, epochs=epochs, lr=lr
    )

    print(
        f"EfficientNet-B0 validation - Accuracy: {acc:.4f}, F1: {f1:.4f}, AUC: {auc:.4f}"
    )
