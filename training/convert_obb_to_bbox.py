import os
import cv2
import numpy as np
import argparse

def convert_obb_to_bbox(label_file, img_width, img_height):
    bboxes = []
    with open(label_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 9:
                class_id = int(parts[0])
                x1, y1 = float(parts[1]) * img_width, float(parts[2]) * img_height
                x2, y2 = float(parts[3]) * img_width, float(parts[4]) * img_height
                x3, y3 = float(parts[5]) * img_width, float(parts[6]) * img_height
                x4, y4 = float(parts[7]) * img_width, float(parts[8]) * img_height
                x_min = min(x1, x2, x3, x4)
                x_max = max(x1, x2, x3, x4)
                y_min = min(y1, y2, y3, y4)
                y_max = max(y1, y2, y3, y4)
                x_center = (x_min + x_max) / 2 / img_width
                y_center = (y_min + y_max) / 2 / img_height
                width = (x_max - x_min) / img_width
                height = (y_max - y_min) / img_height
                bboxes.append((class_id, x_center, y_center, width, height))
    return bboxes

def convert_dataset(input_dir, output_dir):
    for split in ['train', 'val']:
        img_input = os.path.join(input_dir, 'images', split)
        lbl_input = os.path.join(input_dir, 'labels', split)
        img_output = os.path.join(output_dir, 'images', split)
        lbl_output = os.path.join(output_dir, 'labels', split)
        os.makedirs(img_output, exist_ok=True)
        os.makedirs(lbl_output, exist_ok=True)
        if not os.path.exists(img_input):
            print(f"Skipping {split}: {img_input} not found")
            continue
        for img_file in os.listdir(img_input):
            if not img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            img_path = os.path.join(img_input, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            base_name = os.path.splitext(img_file)[0]
            lbl_file = os.path.join(lbl_input, base_name + '.txt')
            import shutil
            shutil.copy(img_path, os.path.join(img_output, img_file))
            if os.path.exists(lbl_file):
                bboxes = convert_obb_to_bbox(lbl_file, w, h)
                out_lbl = os.path.join(lbl_output, base_name + '.txt')
                with open(out_lbl, 'w') as f:
                    for bbox in bboxes:
                        f.write(f"{bbox[0]} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f} {bbox[4]:.6f}\n")
        print(f"Converted {split} split")
    yaml_content = f"""path: {os.path.abspath(output_dir)}
train: images/train
val: images/val

names:
  0: plate
"""
    with open(os.path.join(output_dir, 'data.yaml'), 'w') as f:
        f.write(yaml_content)
    print(f"Created {output_dir}/data.yaml")

def main():
    parser = argparse.ArgumentParser(description="Convert OBB labels to standard YOLO bbox format")
    parser.add_argument("--input", type=str, default="dataset1", help="Input OBB dataset folder")
    parser.add_argument("--output", type=str, default="dataset1_bbox", help="Output bbox dataset folder")
    args = parser.parse_args()
    convert_dataset(args.input, args.output)
    print("Conversion complete!")

if __name__ == "__main__":
    main()
