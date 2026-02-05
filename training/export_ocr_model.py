import os
import argparse

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

def export_to_onnx(model_path, output_path):
    if not TORCH_AVAILABLE:
        print("Error: PyTorch is required for ONNX export")
        return
    from training.train_cnn import LightweightCNN
    checkpoint = torch.load(model_path, map_location='cpu')
    model = LightweightCNN(checkpoint['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    char_height = checkpoint['char_height']
    char_width = checkpoint['char_width']
    dummy_input = torch.randn(1, 1, char_height, char_width)
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print(f"Exported ONNX model: {output_path}")

def export_to_torchscript(model_path, output_path):
    if not TORCH_AVAILABLE:
        print("Error: PyTorch is required for TorchScript export")
        return
    from training.train_cnn import LightweightCNN
    checkpoint = torch.load(model_path, map_location='cpu')
    model = LightweightCNN(checkpoint['num_classes'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    char_height = checkpoint['char_height']
    char_width = checkpoint['char_width']
    dummy_input = torch.randn(1, 1, char_height, char_width)
    traced = torch.jit.trace(model, dummy_input)
    traced.save(output_path)
    print(f"Exported TorchScript model: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Export OCR model to different formats")
    parser.add_argument("--model", type=str, default="model/ocr_cnn.pt", help="Input model path")
    parser.add_argument("--format", type=str, choices=["onnx", "torchscript"], default="onnx")
    parser.add_argument("--output", type=str, help="Output path")
    args = parser.parse_args()
    if args.output is None:
        base = os.path.splitext(args.model)[0]
        args.output = f"{base}.onnx" if args.format == "onnx" else f"{base}_traced.pt"
    if args.format == "onnx":
        export_to_onnx(args.model, args.output)
    else:
        export_to_torchscript(args.model, args.output)

if __name__ == "__main__":
    main()
