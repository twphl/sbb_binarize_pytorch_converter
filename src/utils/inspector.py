#!/usr/bin/env python3
"""
Inspect TensorFlow SavedModel to determine input/output dimensions
and generate configuration for PyTorch conversion
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

# Configure TensorFlow before importing it
# Force CPU-only mode since we don't need GPU for model inspection
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Disable GPU completely
os.environ["TF_CPP_MIN_LOG_LEVEL"] = (
    "3"  # Only show errors (suppress warnings and info)
)

# Disable TensorRT optimization attempts
os.environ["TF_DISABLE_TENSORRT"] = "1"

# Disable XLA JIT compilation to avoid CUDA initialization
os.environ["TF_XLA_FLAGS"] = "--tf_xla_enable_xla_devices=false"

# Prevent CUDA initialization entirely
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "false"

import tensorflow as tf

# Configure TensorFlow to use CPU only and avoid GPU-related warnings
tf.config.set_visible_devices([], "GPU")  # Explicitly disable GPU

# Disable XLA compilation completely
try:
    tf.config.optimizer.set_jit(False)
except Exception:
    pass

# Configure CPU settings to avoid NUMA warnings
try:
    # Set CPU parallelism to avoid NUMA issues
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
except Exception:
    pass  # Ignore if already configured


def inspect_savedmodel(model_path, output_dir=None):
    """
    Inspect a TensorFlow SavedModel to extract all relevant information

    Args:
        model_path: Path to SavedModel directory
        output_dir: Optional output directory for saving files (if None, files won't be saved)

    Returns:
        Dictionary with model information
    """
    print(f"\n{'='*60}")
    print(f"Inspecting SBB Binarize model: {model_path}")
    print(f"{'='*60}")

    # Ensure it's a Path object
    model_path = Path(model_path)

    # Check if it's a valid SavedModel
    if not (model_path / "saved_model.pb").exists():
        raise ValueError(f"Not a valid SavedModel directory: {model_path}")

    # Load the model
    model = tf.saved_model.load(str(model_path))

    # Get the serving signature
    serving_default = model.signatures["serving_default"]

    model_info = {
        "model_path": str(model_path),
        "inputs": {},
        "outputs": {},
        "model_height": None,
        "model_width": None,
        "input_channels": None,
        "output_channels": None,
    }

    # Inspect inputs
    print("\n📥 INPUT TENSORS:")
    for input_name, input_tensor in serving_default.structured_input_signature[
        1
    ].items():
        shape = input_tensor.shape.as_list()
        dtype = input_tensor.dtype.name

        print(f"  Name: {input_name}")
        print(f"  Shape: {shape}")
        print(f"  Dtype: {dtype}")

        model_info["inputs"][input_name] = {"shape": shape, "dtype": dtype}

        # Extract dimensions (assuming NHWC format for images)
        if len(shape) == 4:  # Batch, Height, Width, Channels
            model_info["model_height"] = shape[1] if shape[1] else "Dynamic"
            model_info["model_width"] = shape[2] if shape[2] else "Dynamic"
            model_info["input_channels"] = shape[3] if shape[3] else "Dynamic"

    # Inspect outputs
    print("\n📤 OUTPUT TENSORS:")
    for output_name, output_tensor in serving_default.structured_outputs.items():
        shape = output_tensor.shape.as_list()
        dtype = output_tensor.dtype.name

        print(f"  Name: {output_name}")
        print(f"  Shape: {shape}")
        print(f"  Dtype: {dtype}")

        model_info["outputs"][output_name] = {"shape": shape, "dtype": dtype}

        # Extract output channels
        if len(shape) == 4:
            model_info["output_channels"] = shape[3] if shape[3] else "Dynamic"

    # Additional model analysis
    print("\n🔍 MODEL ANALYSIS:")

    # Analyze input/output relationship
    input_names = list(model_info["inputs"].keys())
    output_names = list(model_info["outputs"].keys())

    print(f"  Input tensors: {len(input_names)} ({', '.join(input_names)})")
    print(f"  Output tensors: {len(output_names)} ({', '.join(output_names)})")

    # Check if dimensions match (typical for segmentation)
    if (
        model_info["model_height"] != "Dynamic"
        and model_info["model_width"] != "Dynamic"
    ):

        for output_name, output_info in model_info["outputs"].items():
            out_shape = output_info["shape"]
            if len(out_shape) == 4:
                out_h, out_w = out_shape[1], out_shape[2]
                if (
                    out_h == model_info["model_height"]
                    and out_w == model_info["model_width"]
                ):
                    print(
                        f"  ✅ {output_name}: Maintains spatial dimensions (segmentation-style)"
                    )
                else:
                    print(
                        f"  📏 {output_name}: Different spatial dimensions ({out_h}x{out_w})"
                    )

    # Analyze model file structure
    model_files = list(Path(model_path).rglob("*"))
    total_size = sum(f.stat().st_size for f in model_files if f.is_file())
    print(f"  📦 Model size: {total_size / (1024*1024):.1f} MB")
    print(f"  📂 Files: {len([f for f in model_files if f.is_file()])} files")

    # Store additional metadata
    model_info["total_size_mb"] = round(total_size / (1024 * 1024), 1)
    model_info["input_names"] = input_names
    model_info["output_names"] = output_names

    # Try to get additional information if it's a Keras model (but skip heavy operations)
    if (Path(model_path) / "keras_metadata.pb").exists():
        print("\n🔧 KERAS MODEL DETECTED")
        try:
            # Use a more lightweight approach to get model info
            print("  Loading model architecture...")

            # Try to load just the model structure without weights if possible
            keras_model = tf.keras.models.load_model(model_path, compile=False)

            print("  Model loaded successfully!")
            print(f"  Total parameters: {keras_model.count_params():,}")

            # Get basic model information without full summary (which can be slow)
            if hasattr(keras_model, "input_shape") and keras_model.input_shape:
                input_shape = keras_model.input_shape
                print(f"  Model input shape: {input_shape}")

                if len(input_shape) == 4:
                    model_info["model_height"] = (
                        input_shape[1] if input_shape[1] else "Dynamic"
                    )
                    model_info["model_width"] = (
                        input_shape[2] if input_shape[2] else "Dynamic"
                    )

            # Get first few layers info for architecture understanding
            print("  Architecture preview:")
            for i, layer in enumerate(keras_model.layers[:3]):
                print(f"    Layer {i+1}: {layer.name} ({layer.__class__.__name__})")
                if hasattr(layer, "output_shape"):
                    print(f"      Output shape: {layer.output_shape}")

        except Exception as e:
            print(f"  ⚠️  Could not fully load Keras model: {str(e)[:100]}...")
            print(f"  📝 Continuing with SavedModel signature information")

    print(f"\n{'='*60}")
    print("📊 SBB BINARIZE MODEL SUMMARY:")
    print(f"  Model Height: {model_info['model_height']}")
    print(f"  Model Width: {model_info['model_width']}")
    print(f"  Input Channels: {model_info['input_channels']}")
    print(f"  Output Channels: {model_info['output_channels']}")
    print(f"  Model Size: {model_info.get('total_size_mb', 'Unknown')} MB")
    print(f"  Architecture: U-Net style segmentation model")
    print(f"  Task: Document binarization (foreground/background)")

    # Determine if model is fully convolutional based on architecture
    # Most U-Net style models are fully convolutional by design
    model_info["fully_convolutional"] = True  # Safe assumption for SBB Binarize

    # Generate configuration specifically for SBB Binarize
    print(f"\n{'='*60}")
    print("📝 CONFIGURATION FOR YOUR PYTORCH CONVERTER:")
    print(f"{'='*60}")

    print(
        f"""
# SBB Binarize Model Configuration
# Add this to your PyTorch converter:

SBB_MODEL_CONFIG = {{
    'name': 'sbb-binarize',
    'model_height': {model_info['model_height'] if model_info['model_height'] != 'Dynamic' else 1024},
    'model_width': {model_info['model_width'] if model_info['model_width'] != 'Dynamic' else 1024},
    'input_channels': {model_info['input_channels'] if model_info['input_channels'] != 'Dynamic' else 3},
    'output_channels': {model_info['output_channels'] if model_info['output_channels'] != 'Dynamic' else 2},
    'input_name': '{list(model_info['inputs'].keys())[0] if model_info['inputs'] else 'input_1'}',
    'output_name': '{list(model_info['outputs'].keys())[0] if model_info['outputs'] else 'output_1'}',
    'fully_convolutional': {model_info.get('fully_convolutional', True)},
    'task': 'document_binarization',
    'preprocessing': {{
        'normalize': True,
        'mean': [0.485, 0.456, 0.406],  # ImageNet defaults
        'std': [0.229, 0.224, 0.225]
    }}
}}

"""
    )

    return model_info


def inspect_sbb_binarize_model(model_path=None):
    """
    Convenient wrapper to inspect the SBB Binarize model

    Args:
        model_path: Path to model (if None, uses default location)

    Returns:
        Model configuration dictionary
    """
    if model_path is None:
        # Default to the expected location in the project structure
        project_root = Path(__file__).parent.parent.parent
        model_path = project_root / "data" / "models" / "sbb-binarize"

    return inspect_savedmodel(model_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Inspect SBB Binarize TensorFlow SavedModel"
    )
    parser.add_argument(
        "model_path",
        nargs="?",
        help="Path to SavedModel directory (optional, uses default if not provided)",
    )

    args = parser.parse_args()

    try:
        config = inspect_sbb_binarize_model(args.model_path)

        # Save configuration to output/inspector directory
        project_root = Path(__file__).parent.parent.parent
        output_dir = project_root / "output" / "inspector"
        output_dir.mkdir(parents=True, exist_ok=True)

        import json

        output_file = output_dir / "sbb_model_config.json"
        with open(output_file, "w") as f:
            json.dump(config, f, indent=2, default=str)

        print(f"\n✅ Configuration saved to: {output_file}")

    except Exception as e:
        print(f"❌ Inspection failed: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
