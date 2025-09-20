#!/usr/bin/env python3
"""
SBB Binarize PyTorch Converter - Interactive CLI
"""

import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "src"))

# Load environment variables
try:
    from dotenv import load_dotenv

    load_dotenv(project_root / ".env")
except ImportError:
    pass


def print_banner():
    """Print the application banner"""
    print("=" * 60)
    print("🔧 SBB Binarize PyTorch Converter")
    print("=" * 60)
    print("Interactive tool for converting TensorFlow models to PyTorch")
    print()


def print_menu():
    """Print the main menu"""
    print("\n📋 Available Actions:")
    print("  1. 🔍 Inspect TensorFlow model")
    print("  2. 🔄 Convert TF model to PyTorch")
    print("  3. 🧪 Test original TensorFlow model")
    print("  4. 🧪 Test converted PyTorch model")
    print("  5. 📊 Run benchmarks")
    print("  6. 📈 View benchmark results")
    print("  7. 📊 Create benchmark visualizations")
    print("  8. 🎨 Visual comparison (side-by-side & overlays)")
    print("  9. ⚙️  Configuration")
    print("  0. 🚪 Exit")
    print()


def action_inspect_model():
    """Action: Inspect TensorFlow SavedModel"""
    print("\n🔍 Model Inspector")
    print("-" * 30)

    # Default model path
    default_model = project_root / "data" / "models" / "sbb-binarize"

    print(f"Default model path: {default_model}")
    model_path = input("Enter model path (or press Enter for default): ").strip()

    if not model_path:
        model_path = default_model
    else:
        model_path = Path(model_path)

    if not model_path.exists():
        print(f"❌ Model path does not exist: {model_path}")
        return

    if not (model_path / "saved_model.pb").exists():
        print(f"❌ Not a valid SavedModel directory (missing saved_model.pb)")
        return

    print(f"\n🔍 Inspecting model: {model_path}")

    try:
        from utils.inspector import inspect_savedmodel

        # Create output directory
        output_dir = project_root / "output" / "inspector"
        output_dir.mkdir(parents=True, exist_ok=True)

        config = inspect_savedmodel(model_path, output_dir)

        # Save config to output_dir/inspector
        config_file = output_dir / "sbb_model_config.json"
        import json

        with open(config_file, "w") as f:
            json.dump(config, f, indent=2, default=str)

        print(f"\n✅ Model configuration saved to: {config_file}")

    except Exception as e:
        print(f"❌ Inspection failed: {e}")
        import traceback

        traceback.print_exc()


def action_convert_model():
    """Action: Convert TensorFlow model to PyTorch"""
    print("\n🔄 Model Conversion")
    print("-" * 30)

    # Default paths
    default_model = project_root / "data" / "models" / "sbb-binarize"
    default_output = project_root / "output" / "pytorch_models"

    print(f"Default TensorFlow model: {default_model}")
    print(f"Default output directory: {default_output}")

    # Get model path
    model_path = input(
        "Enter TensorFlow model path (or press Enter for default): "
    ).strip()
    if not model_path:
        model_path = default_model
    else:
        model_path = Path(model_path)

    if not model_path.exists():
        print(f"❌ Model path does not exist: {model_path}")
        return

    if not (model_path / "saved_model.pb").exists():
        print(f"❌ Not a valid SavedModel directory (missing saved_model.pb)")
        return

    # Get output directory
    output_dir = input("Enter output directory (or press Enter for default): ").strip()
    if not output_dir:
        output_dir = default_output
    else:
        output_dir = Path(output_dir)

    # Get model name
    model_name = input("Enter model name [sbb-binarize]: ").strip()
    if not model_name:
        model_name = "sbb-binarize"

    print(f"\n🚀 Starting conversion...")
    print(f"📂 Source: {model_path}")
    print(f"📂 Output: {output_dir}")
    print(f"🏷️  Name: {model_name}")

    try:
        from conversion.converter import convert_savedmodel_to_pytorch

        pytorch_path = convert_savedmodel_to_pytorch(
            savedmodel_path=str(model_path),
            output_dir=str(output_dir),
            model_name=model_name,
        )

        print(f"\n✅ Conversion completed successfully!")
        print(f"📁 PyTorch model saved: {pytorch_path}")

        # Save conversion info with proper metadata
        import json
        from datetime import datetime

        # Read the saved model info from the converter
        try:
            import torch

            pytorch_model_data = torch.load(pytorch_path, map_location="cpu")
            model_info = pytorch_model_data.get("model_info", {})
        except Exception as e:
            print(f"   ⚠️  Could not read model metadata: {e}")
            model_info = {}

        conversion_info = {
            "source_model": str(model_path),
            "pytorch_model": pytorch_path,
            "onnx_model": str(output_dir / f"{model_name}.onnx"),
            "model_name": model_name,
            "conversion_date": datetime.now().isoformat(),
            "conversion_method": "tf2onnx_to_pytorch",
            "model_config": {
                "height": model_info.get("model_height", 224),
                "width": model_info.get("model_width", 448),
                "input_channels": model_info.get("input_channels", 3),
                "output_channels": model_info.get("output_channels", 2),
                "working_input_format": model_info.get(
                    "working_input_format", "Unknown"
                ),
                "working_input_shape": model_info.get("working_input_shape", "Unknown"),
                "output_shape": model_info.get("output_shape", "Unknown"),
            },
            "files": {
                "tensorflow_model": str(model_path / "saved_model.pb"),
                "onnx_intermediate": str(output_dir / f"{model_name}.onnx"),
                "pytorch_model": pytorch_path,
                "conversion_info": str(
                    output_dir / f"{model_name}_conversion_info.json"
                ),
            },
        }

        info_file = output_dir / f"{model_name}_conversion_info.json"
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(info_file, "w") as f:
            json.dump(conversion_info, f, indent=2, default=str)

        print(f"📋 Conversion info saved: {info_file}")

    except Exception as e:
        print(f"❌ Conversion failed: {e}")
        import traceback

        traceback.print_exc()


def action_test_tensorflow():
    """Action: Test original TensorFlow model"""
    print("\n🧪 Test TensorFlow Model")
    print("-" * 30)

    # Import test function
    from utils.test_models import (test_original_tensorflow_comprehensive,
                                   test_original_tensorflow_single,
                                   test_tensorflow_single_both_modes)

    # Check if test images exist
    test_images_dir = project_root / "data" / "test_images"
    if not test_images_dir.exists():
        print(f"❌ Test images directory not found: {test_images_dir}")
        return

    test_images = list(test_images_dir.glob("*.jpg")) + list(
        test_images_dir.glob("*.png")
    )
    if not test_images:
        print(f"❌ No test images found in: {test_images_dir}")
        return

    print(f"📸 Found {len(test_images)} test images")
    print("\nTest options:")
    print("  1. 🧪 Comprehensive test (all images, both modes)")
    print("  2. 🎯 Single image test (choose mode)")
    print("  3. 🎯 Single image test (both modes)")
    print("  0. ◀️  Back")

    while True:
        choice = input("\nSelect test type [1-3, 0]: ").strip()

        if choice == "0":
            return
        elif choice == "1":
            print("\n🚀 Running comprehensive test...")
            output_dir = project_root / "output" / "tensorflow_test"
            results = test_original_tensorflow_comprehensive(output_dir)

            if not results["success"]:
                print(f"\n❌ Test failed: {results.get('error', 'Unknown error')}")

            # Cleanup after comprehensive test
            from utils.test_models import cleanup_tensorflow_binarizer

            cleanup_tensorflow_binarizer()
            break

        elif choice == "2":
            print(f"\n🎯 Single image test")
            print(f"Default image: {test_images[0].name}")

            use_default = input("Use default image? [Y/n]: ").strip().lower()
            if use_default in ["n", "no"]:
                print("\nAvailable test images:")
                for i, img in enumerate(test_images, 1):
                    print(f"  {i}. {img.name}")

                try:
                    img_choice = int(
                        input(f"Select image [1-{len(test_images)}]: ").strip()
                    )
                    if 1 <= img_choice <= len(test_images):
                        image_path = test_images[img_choice - 1]
                    else:
                        print("Invalid choice, using default")
                        image_path = test_images[0]
                except ValueError:
                    print("Invalid input, using default")
                    image_path = test_images[0]
            else:
                image_path = test_images[0]

            # Ask for processing mode
            mode_choice = input("Use patches mode? [Y/n]: ").strip().lower()
            use_patches = mode_choice not in ["n", "no"]

            print(
                f"\n🚀 Testing {image_path.name} with {'patches' if use_patches else 'full image'} mode..."
            )
            output_dir = project_root / "output" / "tensorflow_test" / "single"

            success = test_original_tensorflow_single(
                image_path=image_path, output_dir=output_dir, use_patches=use_patches
            )

            if not success:
                print(f"\n❌ Single image test failed!")
            break

        elif choice == "3":
            print(f"\n🎯 Single image test (both modes)")
            print(f"Default image: {test_images[0].name}")

            use_default = input("Use default image? [Y/n]: ").strip().lower()
            if use_default in ["n", "no"]:
                print("\nAvailable test images:")
                for i, img in enumerate(test_images, 1):
                    print(f"  {i}. {img.name}")

                try:
                    img_choice = int(
                        input(f"Select image [1-{len(test_images)}]: ").strip()
                    )
                    if 1 <= img_choice <= len(test_images):
                        image_path = test_images[img_choice - 1]
                    else:
                        print("Invalid choice, using default")
                        image_path = test_images[0]
                except ValueError:
                    print("Invalid input, using default")
                    image_path = test_images[0]
            else:
                image_path = test_images[0]

            print(
                f"\n🚀 Testing {image_path.name} with both full image and patches modes..."
            )
            output_dir = project_root / "output" / "tensorflow_test" / "single"

            success = test_tensorflow_single_both_modes(
                image_path=image_path, output_dir=output_dir
            )

            if not success:
                print(f"\n❌ Single image test (both modes) failed!")
            break
        else:
            print("❌ Invalid choice. Please select 1, 2, 3, or 0.")


def action_test_pytorch():
    """Action: Test converted PyTorch model"""
    print("\n🧪 Test PyTorch Model")
    print("-" * 30)

    # Import test functions
    from utils.test_models import (test_pytorch_comprehensive,
                                   test_pytorch_single,
                                   test_pytorch_single_both_modes)

    # Check if PyTorch model exists
    default_pytorch_model = (
        project_root / "output" / "pytorch_models" / "sbb-binarize.pth"
    )
    if not default_pytorch_model.exists():
        print(f"❌ Default PyTorch model not found: {default_pytorch_model}")
        print("💡 Please run action 2 (Convert TF model to PyTorch) first")
        return

    # Check if test images exist
    test_images_dir = project_root / "data" / "test_images"
    if not test_images_dir.exists():
        print(f"❌ Test images directory not found: {test_images_dir}")
        return

    test_images = list(test_images_dir.glob("*.jpg")) + list(
        test_images_dir.glob("*.png")
    )
    if not test_images:
        print(f"❌ No test images found in: {test_images_dir}")
        return

    print(f"🔥 Using PyTorch model: {default_pytorch_model}")
    print(f"📸 Found {len(test_images)} test images")
    print("\nTest options:")
    print("  1. 🧪 Comprehensive test (all images, both modes)")
    print("  2. 🎯 Single image test (choose mode)")
    print("  3. 🎯 Single image test (both modes)")
    print("  0. ◀️  Back")

    while True:
        choice = input("\nSelect test type [1-3, 0]: ").strip()

        if choice == "0":
            return
        elif choice == "1":
            print("\n🚀 Running comprehensive PyTorch test...")
            output_dir = project_root / "output" / "pytorch_test"
            results = test_pytorch_comprehensive(
                output_dir=output_dir, pytorch_model_path=default_pytorch_model
            )

            if not results["success"]:
                print(f"\n❌ Test failed: {results.get('error', 'Unknown error')}")
            break

        elif choice == "2":
            print(f"\n🎯 Single image test")
            print(f"Default image: {test_images[0].name}")

            use_default = input("Use default image? [Y/n]: ").strip().lower()
            if use_default in ["n", "no"]:
                print("\nAvailable test images:")
                for i, img in enumerate(test_images, 1):
                    print(f"  {i}. {img.name}")

                try:
                    img_choice = int(
                        input(f"Select image [1-{len(test_images)}]: ").strip()
                    )
                    if 1 <= img_choice <= len(test_images):
                        image_path = test_images[img_choice - 1]
                    else:
                        print("Invalid choice, using default")
                        image_path = test_images[0]
                except ValueError:
                    print("Invalid input, using default")
                    image_path = test_images[0]
            else:
                image_path = test_images[0]

            # Ask for processing mode
            mode_choice = input("Use patches mode? [Y/n]: ").strip().lower()
            use_patches = mode_choice not in ["n", "no"]

            print(
                f"\n🚀 Testing {image_path.name} with {'patches' if use_patches else 'full image'} mode..."
            )
            output_dir = project_root / "output" / "pytorch_test" / "single"

            success = test_pytorch_single(
                image_path=image_path,
                output_dir=output_dir,
                use_patches=use_patches,
                pytorch_model_path=default_pytorch_model,
            )

            if not success:
                print(f"\n❌ Single PyTorch test failed!")
            break

        elif choice == "3":
            print(f"\n🎯 Single image test (both modes)")
            print(f"Default image: {test_images[0].name}")

            use_default = input("Use default image? [Y/n]: ").strip().lower()
            if use_default in ["n", "no"]:
                print("\nAvailable test images:")
                for i, img in enumerate(test_images, 1):
                    print(f"  {i}. {img.name}")

                try:
                    img_choice = int(
                        input(f"Select image [1-{len(test_images)}]: ").strip()
                    )
                    if 1 <= img_choice <= len(test_images):
                        image_path = test_images[img_choice - 1]
                    else:
                        print("Invalid choice, using default")
                        image_path = test_images[0]
                except ValueError:
                    print("Invalid input, using default")
                    image_path = test_images[0]
            else:
                image_path = test_images[0]

            print(
                f"\n🚀 Testing {image_path.name} with both full image and patches modes..."
            )
            output_dir = project_root / "output" / "pytorch_test" / "single"

            success = test_pytorch_single_both_modes(
                image_path=image_path,
                output_dir=output_dir,
                pytorch_model_path=default_pytorch_model,
            )

            if not success:
                print(f"\n❌ Single PyTorch test (both modes) failed!")
            break
        else:
            print("❌ Invalid choice. Please select 1, 2, 3, or 0.")


def action_benchmark():
    """Action: Run benchmarks"""
    print("\n📊 Run Benchmarks")
    print("-" * 30)

    # Check prerequisites
    test_images_dir = project_root / "data" / "test_images"
    pytorch_model_path = project_root / "output" / "pytorch_models" / "sbb-binarize.pth"

    if not test_images_dir.exists():
        print(f"❌ Test images directory not found: {test_images_dir}")
        return

    if not pytorch_model_path.exists():
        print(f"❌ PyTorch model not found: {pytorch_model_path}")
        print("   Please convert the TensorFlow model first (option 2)")
        return

    # Import and run benchmark
    try:
        from benchmark.benchmark import run_benchmark

        print("🚀 Starting comprehensive benchmark...")
        print("   This may take several minutes...")

        # Run the benchmark
        results = run_benchmark(
            test_images_dir=str(test_images_dir),
            pytorch_model_path=str(pytorch_model_path),
            output_file=str(project_root / "output" / "benchmark_results.csv"),
        )

        if results:
            print(f"\n✅ Benchmark completed successfully!")
            print(
                f"📁 Results saved to: {project_root / 'output' / 'benchmark_results.csv'}"
            )
        else:
            print(f"\n❌ Benchmark failed")

    except ImportError as e:
        print(f"❌ Could not import benchmark module: {e}")
    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        import traceback

        traceback.print_exc()


def action_view_benchmark_results():
    """Action: View benchmark results"""
    print("\n📈 View Benchmark Results")
    print("-" * 30)

    # Check for existing results
    csv_path = project_root / "output" / "benchmark_results.csv"

    try:
        from benchmark.benchmark_summary import print_benchmark_summary

        print_benchmark_summary(str(csv_path) if csv_path.exists() else None)

    except ImportError as e:
        print(f"❌ Could not import benchmark summary module: {e}")
    except Exception as e:
        print(f"❌ Failed to display results: {e}")


def action_visual_comparison():
    """Action: Run visual comparison between TensorFlow and PyTorch models"""
    print("\n🎨 Visual Comparison")
    print("-" * 30)

    # Check prerequisites
    test_images_dir = project_root / "data" / "test_images"
    pytorch_model_path = project_root / "output" / "pytorch_models" / "sbb-binarize.pth"

    if not test_images_dir.exists():
        print(f"❌ Test images directory not found: {test_images_dir}")
        return

    if not pytorch_model_path.exists():
        print(f"❌ PyTorch model not found: {pytorch_model_path}")
        print("   Please convert the TensorFlow model first (option 2)")
        return

    # Check if test images exist
    test_images = list(test_images_dir.glob("*.jpg")) + list(
        test_images_dir.glob("*.png")
    )
    if not test_images:
        print(f"❌ No test images found in: {test_images_dir}")
        return

    print(f"🔥 Using PyTorch model: {pytorch_model_path}")
    print(f"📸 Found {len(test_images)} test images")
    print()
    print("This will create:")
    print("  📊 Side-by-side comparisons (Original | TensorFlow | PyTorch)")
    print("  🎨 Colored overlays showing pixel-level differences")
    print("  📋 2x2 grid comparisons with statistics")
    print("  📈 Agreement statistics for both 'patches' and 'full' modes")
    print("  💾 Organized output with JSON summary")
    print()

    # Ask for confirmation
    confirm = input("Run complete visual comparison? (Y/n): ").strip().lower()
    if confirm in ["n", "no"]:
        print("❌ Visual comparison cancelled")
        return

    try:
        # Import and run the visual comparison
        from utils.visual_comparison import run_visual_comparison

        print("\n🚀 Starting visual comparison...")
        print("   This will process all images in both 'patches' and 'full' modes")
        print("   Please wait, this may take several minutes...")

        # Run the complete visual comparison
        results = run_visual_comparison(
            test_images_dir=str(test_images_dir),
            pytorch_model_path=str(pytorch_model_path),
            output_dir=str(project_root / "output" / "visual_comparison"),
        )

        if results:
            print(f"\n✅ Visual comparison completed successfully!")
            print(f"📁 Results saved to: {results.get('output_directory')}")
            print()

            # Display summary statistics
            summary = results.get("summary", {})
            print("📊 Summary Statistics:")

            for mode in ["patches", "full"]:
                if mode in summary:
                    mode_data = summary[mode]
                    avg_agreement = mode_data.get("avg_agreement", 0)
                    min_agreement = mode_data.get("min_agreement", 0)
                    max_agreement = mode_data.get("max_agreement", 0)

                    print(f"  {mode.capitalize()} mode:")
                    print(f"    Average agreement: {avg_agreement:.1f}%")
                    print(f"    Range: {min_agreement:.1f}% - {max_agreement:.1f}%")

            total_images = results.get("total_images", 0)
            total_comparisons = len(results.get("results", []))

            print()
            print(
                f"📈 Generated {total_comparisons} comparisons from {total_images} images"
            )
            print()
            print("📁 Output structure:")
            print("  • side_by_side/ - Three-panel comparisons")
            print("  • overlays/ - Colored difference maps")
            print("  • full_comparison/ - 2x2 grid layouts")
            print("  • comparison_summary.json - Detailed results data")

        else:
            print(f"\n❌ Visual comparison failed")

    except ImportError as e:
        print(f"❌ Could not import visual comparison module: {e}")
        print("   Please ensure opencv-python is installed:")
        print("   pip install opencv-python")
    except Exception as e:
        print(f"❌ Visual comparison failed: {e}")
        import traceback

        print("   Full error:")
        traceback.print_exc()

        # Cleanup on error
        try:
            from utils.test_models import cleanup_tensorflow_binarizer

            cleanup_tensorflow_binarizer()
        except:
            pass


def action_benchmark_visualizations():
    """Action: Create benchmark visualizations and charts"""
    print("\n📊 Create Benchmark Visualizations")
    print("-" * 30)

    # Check for existing benchmark data
    benchmark_dir = project_root / "output" / "benchmark"

    if not benchmark_dir.exists():
        print(f"❌ Benchmark directory not found: {benchmark_dir}")
        print("   Please run benchmarks first (option 5)")
        return

    # Check for required benchmark files
    required_files = ["summary.json", "benchmark_results.json", "plotting_data.json"]
    missing_files = []

    for filename in required_files:
        if not (benchmark_dir / filename).exists():
            missing_files.append(filename)

    if missing_files:
        print(f"❌ Missing benchmark data files: {', '.join(missing_files)}")
        print("   Please run benchmarks first (option 5)")
        return

    print(f"📁 Found benchmark data in: {benchmark_dir}")
    print()
    print("This will create:")
    print("  • Performance comparison charts (TensorFlow vs PyTorch)")
    print("  • Detailed timing analysis by image and mode")
    print("  • Correlation analysis (performance vs image characteristics)")
    print("  • Comprehensive performance dashboard")
    print("  • Summary report with key insights")
    print()

    confirm = input("Create benchmark visualizations? (Y/n): ").strip().lower()
    if confirm in ["n", "no"]:
        print("❌ Benchmark visualization cancelled")
        return

    try:
        from benchmark.visualize_results import create_benchmark_visualizations

        print("\n🚀 Creating benchmark visualizations...")
        print("   This may take a few moments...")

        # Create all visualizations
        output_dir = create_benchmark_visualizations(
            benchmark_dir=str(benchmark_dir),
            output_dir=str(project_root / "output" / "benchmark_visualizations"),
        )

        print(f"\n✅ Benchmark visualizations completed successfully!")
        print(f"📁 Results saved to: {output_dir}")
        print()
        print("📊 Generated files:")
        print("  • performance_comparison.png - Side-by-side performance charts")
        print("  • detailed_timing_analysis.png - Individual image timing breakdown")
        print("  • correlation_analysis.png - Performance vs image characteristics")
        print("  • performance_dashboard.png - Comprehensive system overview")
        print("  • benchmark_summary_report.txt - Key insights and recommendations")

    except ImportError as e:
        print(f"❌ Could not import benchmark visualization module: {e}")
        print("   Please ensure all dependencies are installed")
    except Exception as e:
        print(f"❌ Benchmark visualization failed: {e}")
        import traceback

        print("   Full error:")
        traceback.print_exc()


def action_configuration():
    """Action: Show/edit configuration"""
    print("\n⚙️  Configuration")
    print("-" * 30)

    # Show current environment
    print("Current environment:")
    print(f"  Project root: {project_root}")
    print(f"  Model directory: {project_root / 'data' / 'models'}")
    print(f"  Output directory: {project_root / 'output'}")
    print(f"  Test images: {project_root / 'data' / 'test_images'}")

    # Check for config files
    config_file = project_root / "output" / "inspector" / "sbb_model_config.json"
    if config_file.exists():
        print(f"  ✅ Model config: {config_file}")

        # Show basic config info
        try:
            import json

            with open(config_file) as f:
                config = json.load(f)
            print(f"    Height: {config.get('model_height', 'Unknown')}")
            print(f"    Width: {config.get('model_width', 'Unknown')}")
            print(f"    Input channels: {config.get('input_channels', 'Unknown')}")
            print(f"    Output channels: {config.get('output_channels', 'Unknown')}")
        except Exception as e:
            print(f"    ❌ Error reading config: {e}")
    else:
        print(f"  ❌ No model config found (run inspector first)")

    # Check for .env file
    env_file = project_root / ".env"
    if env_file.exists():
        print(f"  ✅ Environment file: {env_file}")
    else:
        print(f"  ❌ No .env file found")


def main():
    """Main interactive CLI loop"""
    print_banner()

    # Check basic setup
    if not (project_root / "data" / "models" / "sbb-binarize").exists():
        print("⚠️  Warning: Default model directory not found")
        print(f"   Expected: {project_root / 'data' / 'models' / 'sbb-binarize'}")
        print()

    while True:
        print_menu()

        try:
            choice = input("Select action (0-9): ").strip()

            if choice == "0":
                print("\n👋 Goodbye!")
                break
            elif choice == "1":
                action_inspect_model()
            elif choice == "2":
                action_convert_model()
            elif choice == "3":
                action_test_tensorflow()
            elif choice == "4":
                action_test_pytorch()
            elif choice == "5":
                action_benchmark()
            elif choice == "6":
                action_view_benchmark_results()
            elif choice == "7":
                action_benchmark_visualizations()
            elif choice == "8":
                action_visual_comparison()
            elif choice == "9":
                action_configuration()
            else:
                print("❌ Invalid choice. Please select 0-9.")

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            # Cleanup resources
            from utils.test_models import cleanup_tensorflow_binarizer

            cleanup_tensorflow_binarizer()
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback

            traceback.print_exc()

        # Pause before showing menu again
        input("\nPress Enter to continue...")

    # Final cleanup when exiting
    from utils.test_models import cleanup_tensorflow_binarizer

    cleanup_tensorflow_binarizer()


if __name__ == "__main__":
    main()
