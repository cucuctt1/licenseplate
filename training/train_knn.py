import os
import cv2
import numpy as np
import argparse

CHAR_WIDTH = 20
CHAR_HEIGHT = 30
VALID_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def load_dataset(dataset_dir):
    samples = []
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
            flattened = resized.reshape(-1).astype(np.float32)
            samples.append(flattened)
            labels.append(char_label)
    return np.array(samples, dtype=np.float32), np.array(labels, dtype=np.float32)

def train_knn(dataset_dir, output_dir, k=3):
    print("Loading dataset...")
    samples, labels = load_dataset(dataset_dir)
    print(f"Loaded {len(samples)} samples")
    if len(samples) == 0:
        print("Error: No samples found!")
        return
    os.makedirs(output_dir, exist_ok=True)
    flattened_path = os.path.join(output_dir, "knn_flattened.txt")
    classifications_path = os.path.join(output_dir, "knn_classifications.txt")
    np.savetxt(flattened_path, samples)
    np.savetxt(classifications_path, labels)
    print(f"Saved: {flattened_path}")
    print(f"Saved: {classifications_path}")
    print("Validating KNN model...")
    knn = cv2.ml.KNearest_create()
    knn.train(samples, cv2.ml.ROW_SAMPLE, labels)
    indices = np.random.permutation(len(samples))
    test_size = min(100, len(samples) // 10)
    test_indices = indices[:test_size]
    correct = 0
    for idx in test_indices:
        sample = samples[idx].reshape(1, -1)
        ret, result, neighbours, dist = knn.findNearest(sample, k=k)
        if result[0][0] == labels[idx]:
            correct += 1
    accuracy = correct / test_size * 100
    print(f"Validation accuracy: {accuracy:.2f}% ({correct}/{test_size})")
    print("KNN training complete!")

def main():
    parser = argparse.ArgumentParser(description="Train KNN OCR model")
    parser.add_argument("--dataset", type=str, default="dataset", help="Dataset folder path")
    parser.add_argument("--output", type=str, default="model", help="Output model folder")
    parser.add_argument("--k", type=int, default=3, help="K value for KNN")
    args = parser.parse_args()
    train_knn(args.dataset, args.output, args.k)

if __name__ == "__main__":
    main()
