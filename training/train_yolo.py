import os
import argparse
from ultralytics import YOLO

def train_yolo_plate_detector(data_yaml, epochs=100, imgsz=640, batch=16, device=''):
    model = YOLO('yolov8n.pt')
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device if device else None,
        project='runs/detect',
        name='plate_detector',
        exist_ok=True,
        patience=20,
        save=True,
        plots=True,
        verbose=True
    )
    best_model_path = 'runs/detect/plate_detector/weights/best.pt'
    if os.path.exists(best_model_path):
        import shutil
        os.makedirs('model', exist_ok=True)
        shutil.copy(best_model_path, 'model/yolo_plate.pt')
        print(f"\nModel saved to: model/yolo_plate.pt")
    return results

def train_yolo_obb(data_yaml, epochs=100, imgsz=640, batch=16, device=''):
    model = YOLO('yolov8n-obb.pt')
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device if device else None,
        project='runs/obb',
        name='plate_detector_obb',
        exist_ok=True,
        patience=20,
        save=True,
        plots=True,
        verbose=True
    )
    best_model_path = 'runs/obb/plate_detector_obb/weights/best.pt'
    if os.path.exists(best_model_path):
        import shutil
        os.makedirs('model', exist_ok=True)
        shutil.copy(best_model_path, 'model/yolo_plate.pt')
        print(f"\nModel saved to: model/yolo_plate.pt")
    return results

def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 plate detector")
    parser.add_argument("--data", type=str, default="dataset1/data.yaml", help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="", help="Device: '' for auto, 'cpu', '0' for GPU")
    parser.add_argument("--obb", action="store_true", help="Use OBB (Oriented Bounding Box) model")
    args = parser.parse_args()
    if args.obb:
        print("Training YOLOv8 OBB plate detector...")
        train_yolo_obb(args.data, args.epochs, args.imgsz, args.batch, args.device)
    else:
        print("Training YOLOv8 plate detector...")
        train_yolo_plate_detector(args.data, args.epochs, args.imgsz, args.batch, args.device)

if __name__ == "__main__":
    main()
