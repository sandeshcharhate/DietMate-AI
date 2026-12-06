"""Training script for DietMate AI Faster R-CNN food object detector."""

from __future__ import annotations

import os
import torch
import torchvision
from PIL import Image
from torch.utils.data import Dataset
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


class CustomFoodDataset(Dataset):
    def __init__(self, img_dir: str, label_dir: str, transforms=None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transforms = transforms
        self.imgs = [
            img for img in sorted(os.listdir(img_dir))
            if img.lower().endswith((".jpg", ".png", ".jpeg"))
        ]

    def __getitem__(self, idx: int):
        img_name = self.imgs[idx]
        img_path = os.path.join(self.img_dir, img_name)
        img = Image.open(img_path).convert("RGB")
        img_width, img_height = img.size

        txt_name = os.path.splitext(img_name)[0] + ".txt"
        txt_path = os.path.join(self.label_dir, txt_name)

        boxes = []
        labels = []

        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])

                    xmin = max(0.0, (x_center - width / 2.0) * img_width)
                    xmax = min(float(img_width), (x_center + width / 2.0) * img_width)
                    ymin = max(0.0, (y_center - height / 2.0) * img_height)
                    ymax = min(float(img_height), (y_center + height / 2.0) * img_height)

                    # Skip degenerate bounding boxes to avoid NaN losses during training
                    if xmax <= xmin + 1.0 or ymax <= ymin + 1.0:
                        continue

                    boxes.append([xmin, ymin, xmax, ymax])
                    # Faster R-CNN reserves class 0 for background
                    labels.append(class_id + 1)

        if not boxes:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)

        target = {"boxes": boxes_t, "labels": labels_t}
        if self.transforms is not None:
            img = self.transforms(img)
        return img, target

    def __len__(self) -> int:
        return len(self.imgs)


def get_custom_model(num_classes: int) -> torch.nn.Module:
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_model(
    model: torch.nn.Module,
    train_loader,
    val_loader=None,
    num_epochs: int = 12,
    save_path: str = os.path.join("models", "dietmate_vision_weights.pth"),
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    model.to(device)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.5)

    best_val_loss = float("inf")

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
            optimizer.step()

            train_loss += losses.item()

        scheduler.step()
        msg = f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.4f}"

        if val_loader is not None:
            val_loss = 0.0
            with torch.no_grad():
                for images, targets in val_loader:
                    images = [img.to(device) for img in images]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    loss_dict = model(images, targets)
                    val_loss += sum(loss for loss in loss_dict.values()).item()
            msg += f" | Val Loss: {val_loss:.4f}"
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), save_path)
                msg += " (saved best)"
        else:
            torch.save(model.state_dict(), save_path)

        print(msg)

    print(f"Training finished. Weights saved to '{save_path}'.")


if __name__ == "__main__":
    train_dataset = CustomFoodDataset(
        img_dir=os.path.join("dataset", "train", "images"),
        label_dir=os.path.join("dataset", "train", "labels"),
        transforms=torchvision.transforms.ToTensor(),
    )
    val_dataset = CustomFoodDataset(
        img_dir=os.path.join("dataset", "val", "images"),
        label_dir=os.path.join("dataset", "val", "labels"),
        transforms=torchvision.transforms.ToTensor(),
    )

    collate = lambda x: tuple(zip(*x))
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=2, shuffle=True, collate_fn=collate
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=2, shuffle=False, collate_fn=collate
    )

    print(f"Found {len(train_dataset)} train images and {len(val_dataset)} val images.")
    model = get_custom_model(num_classes=21)
    train_model(model, train_loader, val_loader=val_loader, num_epochs=12)
