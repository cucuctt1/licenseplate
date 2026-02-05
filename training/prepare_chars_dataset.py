import os
import cv2
import numpy as np
import argparse
import shutil

CHAR_WIDTH = 20
CHAR_HEIGHT = 30
VALID_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def preprocess_char_image(img):
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    coords = cv2.findNonZero(255 - binary)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        cropped = binary[y:y+h, x:x+w]
    else:
        cropped = binary
    resized = cv2.resize(cropped, (CHAR_WIDTH, CHAR_HEIGHT), interpolation=cv2.INTER_AREA)
    return resized

def prepare_dataset(input_dir, output_dir):
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    for char in VALID_CHARS:
        os.makedirs(os.path.join(output_dir, char), exist_ok=True)
    for char_folder in os.listdir(input_dir):
        char_path = os.path.join(input_dir, char_folder)
        if not os.path.isdir(char_path):
            continue
        char_label = char_folder.upper()
        if char_label not in VALID_CHARS:
            print(f"Skipping invalid folder: {char_folder}")
            continue
        output_char_dir = os.path.join(output_dir, char_label)
        count = 0
        for img_file in os.listdir(char_path):
            img_path = os.path.join(char_path, img_file)
            try:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                processed = preprocess_char_image(img)
                output_path = os.path.join(output_char_dir, f"char_{count:04d}.png")
                cv2.imwrite(output_path, processed)
                count += 1
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        print(f"Processed {count} images for character '{char_label}'")

def augment_image(img):
    augmented = []
    augmented.append(img)
    rows, cols = img.shape
    for angle in [-5, 5]:
        M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
        rotated = cv2.warpAffine(img, M, (cols, rows), borderValue=255)
        augmented.append(rotated)
    for dx in [-2, 2]:
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        shifted = cv2.warpAffine(img, M, (cols, rows), borderValue=255)
        augmented.append(shifted)
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharpened = cv2.filter2D(img, -1, kernel)
    augmented.append(sharpened)
    return augmented

def augment_dataset(dataset_dir, min_samples=200):
    for char in VALID_CHARS:
        char_dir = os.path.join(dataset_dir, char)
        if not os.path.exists(char_dir):
            continue
        images = [f for f in os.listdir(char_dir) if f.endswith('.png')]
        current_count = len(images)
        if current_count >= min_samples:
            continue
        print(f"Augmenting '{char}': {current_count} -> {min_samples}")
        all_imgs = []
        for img_file in images:
            img = cv2.imread(os.path.join(char_dir, img_file), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                all_imgs.append(img)
        new_count = current_count
        while new_count < min_samples and all_imgs:
            for img in all_imgs:
                if new_count >= min_samples:
                    break
                augmented = augment_image(img)
                for aug_img in augmented[1:]:
                    if new_count >= min_samples:
                        break
                    output_path = os.path.join(char_dir, f"aug_{new_count:04d}.png")
                    cv2.imwrite(output_path, aug_img)
                    new_count += 1

def main():
    parser = argparse.ArgumentParser(description="Prepare character dataset for OCR training")
    parser.add_argument("--input", type=str, required=True, help="Input raw character images folder")
    parser.add_argument("--output", type=str, default="dataset", help="Output processed dataset folder")
    parser.add_argument("--augment", action="store_true", help="Augment dataset to minimum samples")
    parser.add_argument("--min-samples", type=int, default=200, help="Minimum samples per class")
    args = parser.parse_args()
    print("Preparing character dataset...")
    prepare_dataset(args.input, args.output)
    if args.augment:
        print("Augmenting dataset...")
        augment_dataset(args.output, args.min_samples)
    print("Dataset preparation complete!")

if __name__ == "__main__":
    main()
