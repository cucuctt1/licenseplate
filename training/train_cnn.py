import os
import cv2
import numpy as np
import argparse

CHAR_WIDTH = 20
CHAR_HEIGHT = 30
NUM_CLASSES = 36
VALID_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available. CNN training requires torch.")

if TORCH_AVAILABLE:
    class CharDataset(Dataset):
        def __init__(self, images, labels):
            self.images = torch.FloatTensor(images).unsqueeze(1) / 255.0
            self.labels = torch.LongTensor(labels)
        def __len__(self):
            return len(self.labels)
        def __getitem__(self, idx):
            return self.images[idx], self.labels[idx]

    class LightweightCNN(nn.Module):
        def __init__(self, num_classes=NUM_CLASSES):
            super(LightweightCNN, self).__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, kernel_size=3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1))
            )
            self.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(128, num_classes)
            )
        def forward(self, x):
            x = self.features(x)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
            return x

def load_dataset(dataset_dir):
    images = []
    labels = []
    for char in VALID_CHARS:
        char_dir = os.path.join(dataset_dir, char)
        if not os.path.exists(char_dir):
            print(f"Warning: Missing folder for '{char}'")
            continue
        char_label = VALID_CHARS.index(char)
        for img_file in os.listdir(char_dir):
            img_path = os.path.join(char_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            resized = cv2.resize(img, (CHAR_WIDTH, CHAR_HEIGHT))
            images.append(resized)
            labels.append(char_label)
    return np.array(images), np.array(labels)

def train_cnn(dataset_dir, output_dir, epochs=50, batch_size=32, lr=0.001):
    if not TORCH_AVAILABLE:
        print("Error: PyTorch is required for CNN training")
        return
    print("Loading dataset...")
    images, labels = load_dataset(dataset_dir)
    print(f"Loaded {len(images)} samples")
    if len(images) == 0:
        print("Error: No samples found!")
        return
    indices = np.random.permutation(len(images))
    split = int(0.9 * len(images))
    train_idx, val_idx = indices[:split], indices[split:]
    train_dataset = CharDataset(images[train_idx], labels[train_idx])
    val_dataset = CharDataset(images[val_idx], labels[val_idx])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = LightweightCNN(NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    best_acc = 0.0
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "ocr_cnn.pt")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for batch_imgs, batch_labels in train_loader:
            batch_imgs, batch_labels = batch_imgs.to(device), batch_labels.to(device)
            optimizer.zero_grad()
            outputs = model(batch_imgs)
            loss = criterion(outputs, batch_labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_imgs, batch_labels in val_loader:
                batch_imgs, batch_labels = batch_imgs.to(device), batch_labels.to(device)
                outputs = model(batch_imgs)
                _, predicted = torch.max(outputs, 1)
                total += batch_labels.size(0)
                correct += (predicted == batch_labels).sum().item()
        val_acc = 100 * correct / total
        print(f"Epoch {epoch+1}/{epochs} - Loss: {train_loss/len(train_loader):.4f} - Val Acc: {val_acc:.2f}%")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'char_width': CHAR_WIDTH,
                'char_height': CHAR_HEIGHT,
                'num_classes': NUM_CLASSES,
                'valid_chars': VALID_CHARS
            }, model_path)
            print(f"  -> Saved best model (acc: {best_acc:.2f}%)")
    print(f"Training complete! Best accuracy: {best_acc:.2f}%")
    print(f"Model saved: {model_path}")

def main():
    parser = argparse.ArgumentParser(description="Train CNN OCR model")
    parser.add_argument("--dataset", type=str, default="dataset", help="Dataset folder path")
    parser.add_argument("--output", type=str, default="model", help="Output model folder")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    args = parser.parse_args()
    train_cnn(args.dataset, args.output, args.epochs, args.batch, args.lr)

if __name__ == "__main__":
    main()
