import os
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

class CustomFoodDataset(Dataset):
    def __init__(self, img_dir, label_dir, transforms=None):
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.transforms = transforms
        
        # Grab all image files in the directory
        self.imgs = [img for img in sorted(os.listdir(img_dir)) if img.endswith(('.jpg', '.png', '.jpeg'))]

    def __getitem__(self, idx):
        # 1. Load the Image
        img_name = self.imgs[idx]
        img_path = os.path.join(self.img_dir, img_name)
        img = Image.open(img_path).convert("RGB")
        img_width, img_height = img.size
        
        # 2. Find the corresponding YOLO .txt file
        txt_name = os.path.splitext(img_name)[0] + '.txt'
        txt_path = os.path.join(self.label_dir, txt_name)
        
        boxes = []
        labels = []
        
        # 3. Parse YOLO format and convert to Faster R-CNN format
        if os.path.exists(txt_path):
            with open(txt_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    if len(parts) == 5:
                        class_id = int(parts[0])
                        x_center = float(parts[1])
                        y_center = float(parts[2])
                        width = float(parts[3])
                        height = float(parts[4])
                        
                        # Math: Convert normalized YOLO to absolute [xmin, ymin, xmax, ymax]
                        xmin = (x_center - width / 2) * img_width
                        xmax = (x_center + width / 2) * img_width
                        ymin = (y_center - height / 2) * img_height
                        ymax = (y_center + height / 2) * img_height
                        
                        boxes.append([xmin, ymin, xmax, ymax])
                        
                        # PyTorch Faster R-CNN expects class '0' to be the background.
                        # So, we shift all YOLO class IDs up by 1.
                        labels.append(class_id + 1)

        # 4. Format into PyTorch Tensors
        if len(boxes) == 0:
            # Failsafe for images with no bounding boxes
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        
        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        
        if self.transforms is not None:
            img = self.transforms(img)
            
        return img, target

    def __len__(self):
        return len(self.imgs)
    
# --- 1. Model Definition ---
def get_custom_model(num_classes):
    # Load the pre-trained Faster R-CNN model
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    
    # Get the number of input features for the classifier
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    
    # Replace the pre-trained head with a new one for our 21 classes
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model

# --- 2. Training Loop ---
def train_model(model, data_loader, num_epochs=10):
    # Use GPU if available, otherwise use CPU
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Training on device: {device}")
    model.to(device)
    
    # Construct an optimizer (Stochastic Gradient Descent)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)
    
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0
        
        for images, targets in data_loader:
            # Move images and targets to the active device (GPU/CPU)
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            # Forward pass (calculates the loss)
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            # Backward pass (updates the weights)
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            
            epoch_loss += losses.item()
            
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f}")
        
    # Save the custom trained weights
    torch.save(model.state_dict(), "dietmate_vision_weights.pth")
    print("Model saved successfully to 'dietmate_vision_weights.pth'")


# --- 3. Execution Block (Ignition Switch) ---
if __name__ == "__main__":
    # Point these paths to your extracted Kaggle dataset folders
    # Double-check these folder names based on how the zip file extracted!
    img_dir = "dataset/train/images" 
    label_dir = "dataset/train/labels"
    
    # 20 Indian foods + 1 background class
    num_classes = 21 
    
    print("Initializing model...")
    model = get_custom_model(num_classes)
    
    print("Loading dataset...")
    # Apply ToTensor() because PyTorch requires images to be Tensors, not standard images
    food_dataset = CustomFoodDataset(
        img_dir=img_dir, 
        label_dir=label_dir, 
        transforms=torchvision.transforms.ToTensor()
    )
    
    # The DataLoader batches the images together to speed up training
    data_loader = torch.utils.data.DataLoader(
        food_dataset, 
        batch_size=2, 
        shuffle=True, 
        collate_fn=lambda x: tuple(zip(*x)) # Required format for Faster R-CNN
    )
    
    print(f"Found {len(food_dataset)} images. Starting training phase...")
    # We will run 5 epochs for a quick test. You can increase this to 10 or 20 later for better accuracy.
    train_model(model, data_loader, num_epochs=5)