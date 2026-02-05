#!/usr/bin/env python3
"""
Train improved lightweight CNN on Chars74K dataset.
Optimized for RTX 3050 Laptop (4GB VRAM + 2GB shared memory).

Usage:
    python train_chars74k.py --download   # Download dataset from Kaggle
    python train_chars74k.py --train      # Train the model
    python train_chars74k.py --download --train  # Both
"""

import os
import sys
import cv2
import yaml
import shutil
import argparse
import numpy as np
from pathlib import Path

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

PROJECT_ROOT = Path(__file__).parent.parent
DATASET_PATH = PROJECT_ROOT / "unified_char_dataset"  # Use unified dataset first
CHARS74K_PATH = PROJECT_ROOT / "chars74k_dataset"  # Fallback
CONFIG_PATH = Path(__file__).parent / "train_config.yaml"

VALID_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CHAR_WIDTH = 20
CHAR_HEIGHT = 30


def load_config():
    """Load training configuration."""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, 'r') as f:
            return yaml.safe_load(f)
    return {
        'training': {'epochs': 50, 'batch_size': 64, 'learning_rate': 0.001},
        'model': {'base_channels': 32, 'dropout': 0.4},
        'memory': {'mixed_precision': True, 'num_workers': 2}
    }


def download_chars74k():
    """Download Chars74K dataset from Kaggle."""
    print("=" * 60)
    print(" DOWNLOADING CHARS74K DATASET")
    print("=" * 60)
    
    # Setup Kaggle credentials
    kaggle_json = PROJECT_ROOT / "kaggle.json"
    if not kaggle_json.exists():
        print("ERROR: kaggle.json not found!")
        print("Place your Kaggle API key at:", kaggle_json)
        return False
    
    # Copy to ~/.kaggle/
    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(exist_ok=True)
    shutil.copy(kaggle_json, kaggle_dir / "kaggle.json")
    
    # Set permissions (Windows doesn't need chmod)
    if os.name != 'nt':
        os.chmod(kaggle_dir / "kaggle.json", 0o600)
    
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        
        # Try multiple dataset sources
        datasets = [
            "zainabshahkhan/binary-alphanumeric-images",  # 36 classes, binary images
            "harieh/ocr-dataset",  # OCR focused dataset
            "supreethrao/chars74kdigitsenglish",
            "thomasqazwsxedc/chars74k-image-dataset"
        ]
        
        DATASET_PATH.mkdir(exist_ok=True)
        
        for dataset in datasets:
            try:
                print(f"Trying to download: {dataset}")
                api.dataset_download_files(
                    dataset,
                    path=str(DATASET_PATH),
                    unzip=True
                )
                print(f"✓ Downloaded: {dataset}")
                return True
            except Exception as e:
                print(f"  Failed: {e}")
                continue
        
        print("Could not download from Kaggle. Trying alternative...")
        return download_alternative()
        
    except ImportError:
        print("Kaggle package not installed. Installing...")
        os.system("pip install kaggle")
        return download_chars74k()


def download_alternative():
    """Alternative: Generate enhanced synthetic dataset."""
    print("Generating enhanced synthetic dataset as alternative...")
    
    import random
    
    for char in VALID_CHARS:
        char_dir = DATASET_PATH / char
        char_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate 300 samples per character with variations
        for i in range(300):
            img = generate_char_variant(char)
            cv2.imwrite(str(char_dir / f"{char}_{i:04d}.png"), img)
        
        print(f"Generated 300 samples for '{char}'")
    
    print(f"Dataset saved to: {DATASET_PATH}")
    return True


def generate_char_variant(char):
    """Generate a character image with realistic variations."""
    import random
    
    # Larger canvas for better quality
    canvas = np.ones((60, 50), dtype=np.uint8) * 255
    
    # Font variations
    fonts = [
        cv2.FONT_HERSHEY_SIMPLEX,
        cv2.FONT_HERSHEY_DUPLEX,
        cv2.FONT_HERSHEY_TRIPLEX,
        cv2.FONT_HERSHEY_COMPLEX,
    ]
    font = random.choice(fonts)
    font_scale = random.uniform(0.8, 1.2)
    thickness = random.choice([1, 2, 2, 2])  # Bias toward thickness 2
    
    # Get text size and center
    (w, h), baseline = cv2.getTextSize(char, font, font_scale, thickness)
    x = (50 - w) // 2 + random.randint(-3, 3)
    y = (60 + h) // 2 + random.randint(-3, 3)
    
    # Draw character
    cv2.putText(canvas, char, (x, y), font, font_scale, 0, thickness)
    
    # Random augmentations
    aug = random.choice(['none', 'blur', 'noise', 'erode', 'dilate', 'rotate'])
    
    if aug == 'blur':
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0)
    elif aug == 'noise':
        noise = np.random.randint(0, 30, canvas.shape, dtype=np.uint8)
        canvas = cv2.subtract(canvas, noise)
    elif aug == 'erode':
        kernel = np.ones((2, 2), np.uint8)
        canvas = cv2.erode(canvas, kernel, iterations=1)
    elif aug == 'dilate':
        kernel = np.ones((2, 2), np.uint8)
        canvas = cv2.dilate(canvas, kernel, iterations=1)
    elif aug == 'rotate':
        angle = random.uniform(-8, 8)
        M = cv2.getRotationMatrix2D((25, 30), angle, 1.0)
        canvas = cv2.warpAffine(canvas, M, (50, 60), borderValue=255)
    
    # Resize to target
    result = cv2.resize(canvas, (CHAR_WIDTH, CHAR_HEIGHT))
    
    # Invert (white chars on black background)
    result = 255 - result
    
    return result


def prepare_dataset():
    """Prepare and load the dataset."""
    print("\nPreparing dataset...")
    
    images = []
    labels = []
    
    # Try to find dataset - prefer unified, fallback to chars74k
    possible_paths = [
        DATASET_PATH,  # unified_char_dataset
        CHARS74K_PATH,  # chars74k_dataset
        CHARS74K_PATH / "English" / "Fnt",
        CHARS74K_PATH / "English" / "Img" / "GoodImg" / "Bmp",
        CHARS74K_PATH / "chars74k-image-dataset",
    ]
    
    data_path = None
    for p in possible_paths:
        if p.exists() and any(p.iterdir()):
            # Check if it has character folders
            has_chars = any((p / c).exists() for c in VALID_CHARS[:5])
            if has_chars:
                data_path = p
                break
    
    if data_path is None:
        # Look for Sample folders (Chars74K format)
        for p in possible_paths:
            if p.exists():
                sample_dirs = list(p.glob("Sample*"))
                if sample_dirs:
                    data_path = p
                    break
    
    if data_path is None:
        print(f"Dataset not found. Run with --download first.")
        return None, None
    
    print(f"Loading from: {data_path}")
    
    # Check for Chars74K Sample folder structure
    sample_dirs = sorted(data_path.glob("Sample*"))
    
    if sample_dirs:
        # Chars74K format: Sample001=0, Sample002=1, ..., Sample010=9, Sample011=A, etc.
        char_mapping = {}
        for i, char in enumerate("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"):
            char_mapping[f"Sample{i+1:03d}"] = char.upper() if char.isalpha() else char
        
        for sample_dir in sample_dirs:
            sample_name = sample_dir.name
            if sample_name not in char_mapping:
                continue
            
            char = char_mapping[sample_name]
            if char not in VALID_CHARS:
                continue
            
            char_label = VALID_CHARS.index(char)
            
            for img_file in sample_dir.glob("*.*"):
                if img_file.suffix.lower() not in ['.png', '.jpg', '.jpeg', '.bmp']:
                    continue
                
                img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                
                # Preprocess
                img = preprocess_char_image(img)
                images.append(img)
                labels.append(char_label)
    else:
        # Simple folder structure (one folder per character)
        for char in VALID_CHARS:
            char_dir = data_path / char
            if not char_dir.exists():
                continue
            
            char_label = VALID_CHARS.index(char)
            
            for img_file in char_dir.glob("*.*"):
                if img_file.suffix.lower() not in ['.png', '.jpg', '.jpeg', '.bmp']:
                    continue
                
                img = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                
                img = preprocess_char_image(img)
                images.append(img)
                labels.append(char_label)
    
    if not images:
        print("No images found in dataset!")
        return None, None
    
    print(f"Loaded {len(images)} images")
    
    # Print class distribution
    unique, counts = np.unique(labels, return_counts=True)
    print(f"Classes: {len(unique)}, Samples per class: {counts.min()}-{counts.max()}")
    
    return np.array(images), np.array(labels)


def preprocess_char_image(img):
    """Preprocess a character image for training."""
    # Ensure grayscale
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Resize to target size
    img = cv2.resize(img, (CHAR_WIDTH, CHAR_HEIGHT))
    
    # Normalize contrast
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

    # Binarize to match runtime preprocessing
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ensure white-on-black (foreground is white)
    if np.mean(img) > 127:
        img = 255 - img
    
    return img


# ============================================================
# IMPROVED LIGHTWEIGHT CNN MODEL
# ============================================================

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader, random_split
    from torch.cuda.amp import autocast, GradScaler
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("PyTorch not available!")


if TORCH_AVAILABLE:
    
    class DepthwiseSeparableConv(nn.Module):
        """Depthwise separable convolution - more efficient than standard conv."""
        def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
            super().__init__()
            self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, 
                                       stride, padding, groups=in_channels, bias=False)
            self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
            self.bn = nn.BatchNorm2d(out_channels)
            self.relu = nn.ReLU(inplace=True)
        
        def forward(self, x):
            x = self.depthwise(x)
            x = self.pointwise(x)
            x = self.bn(x)
            x = self.relu(x)
            return x
    
    
    class SEBlock(nn.Module):
        """Squeeze-and-Excitation block for channel attention."""
        def __init__(self, channels, reduction=4):
            super().__init__()
            self.squeeze = nn.AdaptiveAvgPool2d(1)
            self.excite = nn.Sequential(
                nn.Linear(channels, channels // reduction, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(channels // reduction, channels, bias=False),
                nn.Sigmoid()
            )
        
        def forward(self, x):
            b, c, _, _ = x.size()
            y = self.squeeze(x).view(b, c)
            y = self.excite(y).view(b, c, 1, 1)
            return x * y
    
    
    class LightweightCNN_v2(nn.Module):
        """
        Improved lightweight CNN for character recognition.
        
        Features:
        - Depthwise separable convolutions (reduce params by ~8-9x)
        - Squeeze-and-Excitation attention
        - Residual connections
        - Optimized for 4GB VRAM
        
        Total params: ~50K (vs ~200K+ for standard CNN)
        """
        def __init__(self, num_classes=36, base_channels=32, dropout=0.4):
            super().__init__()
            
            # Initial convolution
            self.conv1 = nn.Sequential(
                nn.Conv2d(1, base_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(base_channels),
                nn.ReLU(inplace=True)
            )
            
            # Block 1
            self.block1 = nn.Sequential(
                DepthwiseSeparableConv(base_channels, base_channels * 2),
                SEBlock(base_channels * 2),
                nn.MaxPool2d(2, 2)
            )
            
            # Block 2 with residual
            self.block2_conv = DepthwiseSeparableConv(base_channels * 2, base_channels * 2)
            self.block2_se = SEBlock(base_channels * 2)
            self.block2_pool = nn.MaxPool2d(2, 2)
            
            # Block 3
            self.block3 = nn.Sequential(
                DepthwiseSeparableConv(base_channels * 2, base_channels * 4),
                SEBlock(base_channels * 4),
                nn.AdaptiveAvgPool2d((1, 1))
            )
            
            # Classifier
            self.classifier = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(base_channels * 4, base_channels * 2),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout / 2),
                nn.Linear(base_channels * 2, num_classes)
            )
            
            # Initialize weights
            self._initialize_weights()
        
        def _initialize_weights(self):
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)
                elif isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, 0, 0.01)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
        
        def forward(self, x):
            x = self.conv1(x)
            x = self.block1(x)
            
            # Block 2 with residual
            identity = x
            x = self.block2_conv(x)
            x = self.block2_se(x)
            x = x + identity  # Residual connection
            x = self.block2_pool(x)
            
            x = self.block3(x)
            x = x.view(x.size(0), -1)
            x = self.classifier(x)
            return x
    
    
    class CharDataset(Dataset):
        """Character dataset with augmentation."""
        def __init__(self, images, labels, augment=False):
            self.images = torch.FloatTensor(images).unsqueeze(1) / 255.0
            self.labels = torch.LongTensor(labels)
            self.augment = augment
        
        def __len__(self):
            return len(self.labels)
        
        def __getitem__(self, idx):
            img = self.images[idx]
            label = self.labels[idx]
            
            if self.augment and torch.rand(1).item() > 0.5:
                img = self._augment(img)
            
            return img, label
        
        def _augment(self, img):
            """Apply random augmentation."""
            img_np = (img.squeeze(0).cpu().numpy() * 255.0).astype(np.uint8)

            # Random blur (plate defocus)
            if np.random.rand() < 0.25:
                k = np.random.choice([3, 5])
                img_np = cv2.GaussianBlur(img_np, (k, k), 0)

            # Random erode/dilate (stroke thickness)
            if np.random.rand() < 0.25:
                kernel = np.ones((2, 2), np.uint8)
                if np.random.rand() < 0.5:
                    img_np = cv2.erode(img_np, kernel, iterations=1)
                else:
                    img_np = cv2.dilate(img_np, kernel, iterations=1)

            # Random rotation and shift
            if np.random.rand() < 0.35:
                angle = np.random.uniform(-8, 8)
                tx = np.random.randint(-2, 3)
                ty = np.random.randint(-2, 3)
                M = cv2.getRotationMatrix2D((CHAR_WIDTH / 2, CHAR_HEIGHT / 2), angle, 1.0)
                M[0, 2] += tx
                M[1, 2] += ty
                img_np = cv2.warpAffine(img_np, M, (CHAR_WIDTH, CHAR_HEIGHT), borderValue=0)

            # Random noise
            if np.random.rand() < 0.3:
                noise = np.random.normal(0, 12, img_np.shape).astype(np.int16)
                img_np = np.clip(img_np.astype(np.int16) + noise, 0, 255).astype(np.uint8)

            img_aug = torch.from_numpy(img_np).float().unsqueeze(0) / 255.0
            return img_aug


def train_model(config=None):
    """Train the improved CNN model."""
    if not TORCH_AVAILABLE:
        print("PyTorch required for training!")
        return
    
    if config is None:
        config = load_config()
    
    print("=" * 60)
    print(" TRAINING IMPROVED LIGHTWEIGHT CNN")
    print("=" * 60)
    
    # Load dataset
    images, labels = prepare_dataset()
    if images is None:
        return
    
    # Split dataset
    val_split = config.get('validation', {}).get('split', 0.15)
    n_val = int(len(images) * val_split)
    indices = np.random.permutation(len(images))
    
    train_images = images[indices[n_val:]]
    train_labels = labels[indices[n_val:]]
    val_images = images[indices[:n_val]]
    val_labels = labels[indices[:n_val]]
    
    print(f"Train: {len(train_images)}, Val: {len(val_images)}")
    
    # Create datasets
    train_dataset = CharDataset(train_images, train_labels, augment=True)
    val_dataset = CharDataset(val_images, val_labels, augment=False)
    
    # DataLoaders optimized for 4GB VRAM (num_workers=0 for Windows compatibility)
    batch_size = config.get('training', {}).get('batch_size', 64)
    num_workers = 0  # Windows doesn't handle multiprocessing well with local classes
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                              shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers, pin_memory=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Model
    model_config = config.get('model', {})
    model = LightweightCNN_v2(
        num_classes=36,
        base_channels=model_config.get('base_channels', 32),
        dropout=model_config.get('dropout', 0.4)
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {total_params:,} total, {trainable_params:,} trainable")
    
    # Optimizer
    train_config = config.get('training', {})
    lr = train_config.get('learning_rate', 0.001)
    weight_decay = train_config.get('weight_decay', 0.0001)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    
    # Scheduler
    epochs = train_config.get('epochs', 50)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    
    # Loss
    criterion = nn.CrossEntropyLoss()
    
    # Mixed precision for memory efficiency
    use_amp = config.get('memory', {}).get('mixed_precision', True) and device.type == 'cuda'
    scaler = GradScaler() if use_amp else None
    
    if use_amp:
        print("Using mixed precision training (FP16)")
    
    # Training loop
    best_acc = 0.0
    model_dir = PROJECT_ROOT / "model"
    model_dir.mkdir(exist_ok=True)
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0.0
        
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            if use_amp:
                with autocast():
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item()
        
        scheduler.step()
        
        # Validate
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                if use_amp:
                    with autocast():
                        outputs = model(images)
                else:
                    outputs = model(images)
                
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        val_acc = 100.0 * correct / total
        avg_loss = train_loss / len(train_loader)
        
        print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val Acc: {val_acc:.2f}%", end="")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'accuracy': val_acc,
                'epoch': epoch,
                'config': config
            }, model_dir / "ocr_cnn.pt")
            print(f" -> Saved (best: {best_acc:.2f}%)")
        else:
            print()
    
    print(f"\nTraining complete! Best accuracy: {best_acc:.2f}%")
    print(f"Model saved: {model_dir / 'ocr_cnn.pt'}")
    
    # Also save for runtime compatibility
    torch.save(model.state_dict(), model_dir / "ocr_cnn_weights.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train OCR on Chars74K")
    parser.add_argument("--download", action="store_true", help="Download Chars74K dataset")
    parser.add_argument("--train", action="store_true", help="Train the model")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    
    args = parser.parse_args()
    
    if not args.download and not args.train:
        parser.print_help()
        print("\nExample:")
        print("  python train_chars74k.py --download --train")
        sys.exit(0)
    
    config = load_config()
    
    if args.epochs:
        config['training']['epochs'] = args.epochs
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    
    if args.download:
        download_chars74k()
    
    if args.train:
        train_model(config)
