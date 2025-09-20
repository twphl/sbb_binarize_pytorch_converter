#!/usr/bin/env python3
"""
TensorFlow SavedModel to PyTorch Converter
"""

import os
import subprocess
import sys

import onnx
import onnx2torch # type: ignore
import torch


def convert_savedmodel_to_pytorch(
    savedmodel_path: str,
    output_dir: str = "pytorch_models",
    model_name: str = "converted_model",
):
    """
    Convert TensorFlow SavedModel to PyTorch with proper format handling

    Args:
        savedmodel_path: Path to TensorFlow SavedModel directory
        output_dir: Directory to save converted models
        model_name: Base name for output files

    Returns:
        str: Path to the converted PyTorch model
    """

    # Ensure paths exist
    if not os.path.exists(savedmodel_path):
        raise FileNotFoundError(f"SavedModel not found: {savedmodel_path}")

    os.makedirs(output_dir, exist_ok=True)

    # File paths
    onnx_path = os.path.join(output_dir, f"{model_name}.onnx")
    pytorch_path = os.path.join(output_dir, f"{model_name}.pth")

    # Step 1: Convert SavedModel to ONNX with explicit input format
    print("\n📦 Step 1: TensorFlow SavedModel → ONNX")

    # Use sys.executable to get the current Python interpreter
    cmd = [
        sys.executable,
        "-m",
        "tf2onnx.convert",
        "--saved-model",
        savedmodel_path,
        "--output",
        onnx_path,
        "--opset",
        "11",
        "--verbose",
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, cwd=".")

    if result.returncode == 0:
        print(f"✅ ONNX model saved: {onnx_path}")
    else:
        print(f"❌ ONNX conversion failed:")
        print(result.stderr)
        raise RuntimeError("ONNX conversion failed")

    # Step 2: Convert ONNX to PyTorch
    print("\n🔄 Step 2: ONNX → PyTorch")

    try:
        # Load ONNX model
        onnx_model = onnx.load(onnx_path)
        print(f"📥 Loaded ONNX model: {onnx_path}")

        # Convert to PyTorch
        pytorch_model = onnx2torch.convert(onnx_model)
        print("✅ Converted to PyTorch")

        # Create model info (adjust these based on your model)
        model_info = {
            "model_height": 224,
            "model_width": 448,
            "input_channels": 3,
            "output_channels": 2,
            "input_format": "NHWC",  # Converted model may still expect TF format
            "expected_pytorch_format": "NCHW",  # What PyTorch normally uses
        }

        # Save with metadata
        checkpoint = {
            "model": pytorch_model,
            "model_info": model_info,
            "conversion_method": "tf2onnx_to_pytorch",
        }

        torch.save(checkpoint, pytorch_path)
        print(f"💾 PyTorch model saved: {pytorch_path}")

        # Step 3: Test the model with dummy input
        print("\n🧪 Testing converted model...")

        # Try different input formats to find the correct one
        test_formats = [
            ("NHWC (TF-style)", (1, 224, 448, 3)),
            ("NCHW (PyTorch-style)", (1, 3, 224, 448)),
        ]

        pytorch_model.eval()
        test_success = False

        for format_name, shape in test_formats:
            try:
                print(f"   Testing {format_name}: {shape}")
                test_input = torch.randn(*shape)

                with torch.no_grad():
                    output = pytorch_model(test_input)
                    print(f"   ✅ {format_name} successful!")
                    print(f"      Input shape: {test_input.shape}")
                    print(f"      Output shape: {output.shape}")

                    # Update model info with working format
                    model_info["working_input_format"] = format_name
                    model_info["working_input_shape"] = shape
                    model_info["output_shape"] = tuple(output.shape)
                    test_success = True
                    break

            except Exception as e:
                print(f"   ❌ {format_name} failed: {str(e)[:100]}...")
                continue

        if not test_success:
            print(f"   ⚠️  Could not find working input format, but model was saved")
            print(f"   📝 You may need to adjust input format when using the model")

        # Save updated model info
        checkpoint["model_info"] = model_info
        torch.save(checkpoint, pytorch_path)

        print(f"\n🎉 Conversion completed successfully!")
        print(f"📁 PyTorch model: {pytorch_path}")

        return pytorch_path

    except Exception as e:
        print(f"❌ PyTorch conversion failed: {e}")
        raise


def convert_sbb_binarize(
    input_dir: str = "models/sbb-binarize", output_dir: str = "pytorch_models"
):
    """
    Convert SBB Binarize model specifically

    Args:
        input_dir: Directory containing the sbb-binarize SavedModel
        output_dir: Directory to save converted model

    Returns:
        str: Path to converted PyTorch model
    """
    return convert_savedmodel_to_pytorch(
        savedmodel_path=input_dir, output_dir=output_dir, model_name="sbb-binarize"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert TensorFlow SavedModel to PyTorch"
    )
    parser.add_argument("savedmodel", help="Path to TensorFlow SavedModel directory")
    parser.add_argument(
        "--output",
        "-o",
        default="pytorch_models",
        help="Output directory for converted model",
    )
    parser.add_argument(
        "--name", "-n", default="converted_model", help="Base name for output files"
    )

    args = parser.parse_args()

    try:
        pytorch_path = convert_savedmodel_to_pytorch(
            savedmodel_path=args.savedmodel,
            output_dir=args.output,
            model_name=args.name,
        )
        print(f"\n🎯 Success! PyTorch model saved at: {pytorch_path}")

    except Exception as e:
        print(f"\n💥 Conversion failed: {e}")
        sys.exit(1)
