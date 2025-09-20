#!/usr/bin/env python3
"""
Testing utilities for both TensorFlow and PyTorch SBB Binarizers
"""

import sys
import time
from glob import glob
from pathlib import Path

import cv2
import numpy as np

# Get project root for imports
project_root = Path(__file__).parent.parent.parent

# Global binarizer instances to avoid duplicate initialization
_tf_binarizer = None
_pytorch_binarizer = None


# Global binarizer instances to avoid duplicate initialization
_tf_binarizer = None
_pytorch_binarizer = None


def get_tensorflow_binarizer(force_reinit=False):
    """
    Get or initialize the TensorFlow binarizer instance

    Args:
        force_reinit: Force reinitialization even if already exists

    Returns:
        SbbBinarizer: Initialized TensorFlow binarizer
    """
    global _tf_binarizer

    if _tf_binarizer is None or force_reinit:
        # Import original TensorFlow implementation
        sbb_original_path = project_root / "src" / "sbb_b_original"
        if str(sbb_original_path) not in sys.path:
            sys.path.insert(0, str(sbb_original_path))

        try:
            from sbb_binarize import SbbBinarizer  # type: ignore
        except ImportError as e:
            print(f"❌ Could not import SbbBinarizer: {e}")
            print(
                f"   Make sure the original sbb_binarize module is in: {sbb_original_path}"
            )
            raise

        # Check model exists
        model_parent_path = project_root / "data" / "models"
        model_path = project_root / "data" / "models" / "sbb-binarize"

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        if not (model_path / "saved_model.pb").exists():
            raise FileNotFoundError(
                f"SavedModel not found: {model_path}/saved_model.pb"
            )

        # Initialize binarizer (only print message if creating new instance)
        if _tf_binarizer is None:
            print("🚀 Initializing TensorFlow SBB Binarizer...")
        else:
            print("🔄 Reinitializing TensorFlow SBB Binarizer...")

        start_init = time.time()
        _tf_binarizer = SbbBinarizer(str(model_parent_path))
        init_time = time.time() - start_init
        print(f"✅ Binarizer initialized in {init_time:.2f}s")

    return _tf_binarizer


def cleanup_tensorflow_binarizer():
    """Clean up the global TensorFlow binarizer instance"""
    global _tf_binarizer

    if _tf_binarizer is not None:
        try:
            _tf_binarizer.end_session()
            print("🧹 TensorFlow session cleaned up")
        except Exception as e:
            print(f"⚠️  Session cleanup warning: {e}")
        finally:
            _tf_binarizer = None


def test_original_tensorflow_comprehensive(output_dir=None):
    """
    Comprehensive test of the original TensorFlow implementation
    Tests both full image and patch-based modes on all test images

    Args:
        output_dir: Directory to save results (defaults to output/tensorflow_test)

    Returns:
        dict: Test results with timing and success info
    """
    print("=" * 60)
    print("🧪 COMPREHENSIVE TENSORFLOW SBB BINARIZER TEST")
    print("=" * 60)

    # Setup paths
    if output_dir is None:
        output_dir = project_root / "output" / "tensorflow_test"
    output_dir = Path(output_dir)

    # The original SbbBinarizer expects the parent directory containing model subdirectories
    model_parent_path = project_root / "data" / "models"
    model_path = project_root / "data" / "models" / "sbb-binarize"
    test_images_dir = project_root / "data" / "test_images"

    print(f"📂 Model parent dir: {model_parent_path}")
    print(f"📂 Model SavedModel: {model_path}")
    print(f"🖼️  Test images: {test_images_dir}")
    print(f"📁 Output: {output_dir}")

    # Check prerequisites
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        return {"success": False, "error": "Model not found"}

    if not (model_path / "saved_model.pb").exists():
        print(f"❌ SavedModel not found: {model_path}/saved_model.pb")
        return {"success": False, "error": "SavedModel file not found"}

    if not test_images_dir.exists():
        print(f"❌ Test images directory not found: {test_images_dir}")
        return {"success": False, "error": "Test images directory not found"}

    # Get all test images
    test_images = list(test_images_dir.glob("*.jpg")) + list(
        test_images_dir.glob("*.png")
    )
    if not test_images:
        print(f"❌ No test images found in: {test_images_dir}")
        return {"success": False, "error": "No test images found"}

    print(f"📸 Found {len(test_images)} test images")

    # Create output directories
    output_full = output_dir / "full_image"
    output_patches = output_dir / "patches"
    output_full.mkdir(parents=True, exist_ok=True)
    output_patches.mkdir(parents=True, exist_ok=True)

    results = {
        "success": True,
        "total_images": len(test_images),
        "processed_images": 0,
        "full_image_results": {},
        "patches_results": {},
        "total_time": 0,
        "errors": [],
    }

    try:
        # Get shared TensorFlow binarizer instance
        binarizer = get_tensorflow_binarizer()

        # Test each image with both modes
        for i, image_path in enumerate(test_images, 1):
            image_name = image_path.stem
            print(f"\n📸 Processing image {i}/{len(test_images)}: {image_name}")

            try:
                # Load image to check dimensions
                img = cv2.imread(str(image_path))
                if img is None:
                    print(f"  ❌ Could not load image: {image_path}")
                    results["errors"].append(f"Could not load {image_name}")
                    continue

                h, w = img.shape[:2]
                print(f"  📏 Image dimensions: {w}x{h}")

                # Test 1: Full image mode
                print("  🖼️  Testing full image mode...")
                start_time = time.time()

                try:
                    result_full = binarizer.run(
                        image_path=str(image_path), use_patches=False
                    )

                    full_time = time.time() - start_time
                    output_path_full = output_full / f"{image_name}_full.png"
                    cv2.imwrite(str(output_path_full), result_full)

                    results["full_image_results"][image_name] = {
                        "success": True,
                        "time": full_time,
                        "output_path": str(output_path_full),
                    }
                    print(f"    ✅ Full image mode: {full_time:.2f}s")

                except Exception as e:
                    results["full_image_results"][image_name] = {
                        "success": False,
                        "error": str(e),
                        "time": time.time() - start_time,
                    }
                    print(f"    ❌ Full image mode failed: {e}")
                    results["errors"].append(f"{image_name} full mode: {e}")

                # Test 2: Patches mode
                print("  🧩 Testing patches mode...")
                start_time = time.time()

                try:
                    result_patches = binarizer.run(
                        image_path=str(image_path), use_patches=True
                    )

                    patches_time = time.time() - start_time
                    output_path_patches = output_patches / f"{image_name}_patches.png"
                    cv2.imwrite(str(output_path_patches), result_patches)

                    results["patches_results"][image_name] = {
                        "success": True,
                        "time": patches_time,
                        "output_path": str(output_path_patches),
                    }
                    print(f"    ✅ Patches mode: {patches_time:.2f}s")

                except Exception as e:
                    results["patches_results"][image_name] = {
                        "success": False,
                        "error": str(e),
                        "time": time.time() - start_time,
                    }
                    print(f"    ❌ Patches mode failed: {e}")
                    results["errors"].append(f"{image_name} patches mode: {e}")

                results["processed_images"] += 1

            except Exception as e:
                print(f"  ❌ Failed to process {image_name}: {e}")
                results["errors"].append(f"Processing {image_name}: {e}")

        # Note: Don't cleanup here as binarizer might be reused
        # Use cleanup_tensorflow_binarizer() explicitly when done

        # Calculate summary statistics
        full_successes = sum(
            1 for r in results["full_image_results"].values() if r["success"]
        )
        patches_successes = sum(
            1 for r in results["patches_results"].values() if r["success"]
        )

        full_times = [
            r["time"] for r in results["full_image_results"].values() if r["success"]
        ]
        patches_times = [
            r["time"] for r in results["patches_results"].values() if r["success"]
        ]

        results["total_time"] = sum(full_times) + sum(patches_times)

        # Print summary
        print(f"\n{'='*60}")
        print("📊 TEST SUMMARY")
        print(f"{'='*60}")
        print(f"Total images: {results['total_images']}")
        print(f"Processed images: {results['processed_images']}")
        print(f"Full image successes: {full_successes}/{len(test_images)}")
        print(f"Patches successes: {patches_successes}/{len(test_images)}")

        if full_times:
            print(f"Full image avg time: {np.mean(full_times):.2f}s")
        if patches_times:
            print(f"Patches avg time: {np.mean(patches_times):.2f}s")

        print(f"Total processing time: {results['total_time']:.2f}s")

        if results["errors"]:
            print(f"\n⚠️  Errors ({len(results['errors'])}):")
            for error in results["errors"]:
                print(f"  - {error}")

        print(f"\n📁 Results saved to:")
        print(f"  Full image: {output_full}")
        print(f"  Patches: {output_patches}")

        return results

    except Exception as e:
        print(f"❌ Test initialization failed: {e}")
        import traceback

        traceback.print_exc()
        return {"success": False, "error": f"Initialization failed: {e}"}


def test_original_tensorflow_single(image_path=None, output_dir=None, use_patches=True):
    """
    Test the original TensorFlow implementation on a single image

    Args:
        image_path: Path to test image (defaults to first test image)
        output_dir: Directory to save results (defaults to output/tensorflow_test)
        use_patches: Whether to use patch-based processing

    Returns:
        bool: Success status
    """
    print("=" * 60)
    print("🧪 TESTING ORIGINAL TENSORFLOW SBB BINARIZER (SINGLE IMAGE)")
    print("=" * 60)

    try:
        # Setup paths
        if output_dir is None:
            output_dir = project_root / "output" / "tensorflow_test"
        if image_path is None:
            test_images_dir = project_root / "data" / "test_images"
            test_images = list(test_images_dir.glob("*.jpg")) + list(
                test_images_dir.glob("*.png")
            )
            if not test_images:
                print(f"❌ No test images found in: {test_images_dir}")
                return False
            image_path = test_images[0]

        model_parent_path = project_root / "data" / "models"
        model_path = project_root / "data" / "models" / "sbb-binarize"

        print(f"📂 Model parent dir: {model_parent_path}")
        print(f"📂 Model SavedModel: {model_path}")
        print(f"🖼️  Test image: {image_path}")
        print(f"📁 Output: {output_dir}")
        print(f"🧩 Use patches: {use_patches}")

        # Check if files exist
        if not model_path.exists():
            print(f"❌ Model not found: {model_path}")
            return False

        if not (model_path / "saved_model.pb").exists():
            print(f"❌ SavedModel not found: {model_path}/saved_model.pb")
            return False

        if not Path(image_path).exists():
            print(f"❌ Test image not found: {image_path}")
            return False

        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Get shared TensorFlow binarizer instance
        binarizer = get_tensorflow_binarizer()

        print("📊 Running binarization...")
        start_time = time.time()
        result = binarizer.run(image_path=str(image_path), use_patches=use_patches)
        process_time = time.time() - start_time

        # Save result
        mode_str = "patches" if use_patches else "full"
        output_path = Path(output_dir) / f"tensorflow_result_{mode_str}.png"
        cv2.imwrite(str(output_path), result)

        # Note: Don't cleanup here as binarizer might be reused

        print(f"✅ TensorFlow test completed successfully!")
        print(f"⏱️  Processing time: {process_time:.2f}s")
        print(f"📄 Result saved: {output_path}")
        return True

    except Exception as e:
        print(f"❌ TensorFlow test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_pytorch_comprehensive(output_dir=None, pytorch_model_path=None):
    """
    Comprehensive test of the converted PyTorch implementation
    Tests both full image and patch-based modes on all test images

    Args:
        output_dir: Directory to save results (defaults to output/pytorch_test)
        pytorch_model_path: Path to the PyTorch model file

    Returns:
        dict: Test results with timing and success info
    """
    print("=" * 60)
    print("🧪 COMPREHENSIVE PYTORCH SBB BINARIZER TEST")
    print("=" * 60)

    # Setup paths
    if output_dir is None:
        output_dir = project_root / "output" / "pytorch_test"
    output_dir = Path(output_dir)

    if pytorch_model_path is None:
        pytorch_model_path = (
            project_root / "output" / "pytorch_models" / "sbb-binarize.pth"
        )
    else:
        pytorch_model_path = Path(pytorch_model_path)

    test_images_dir = project_root / "data" / "test_images"

    print(f"🔥 PyTorch model: {pytorch_model_path}")
    print(f"🖼️  Test images: {test_images_dir}")
    print(f"📁 Output: {output_dir}")

    # Check prerequisites
    if not pytorch_model_path.exists():
        print(f"❌ PyTorch model not found: {pytorch_model_path}")
        return {"success": False, "error": f"Model not found: {pytorch_model_path}"}

    if not test_images_dir.exists():
        print(f"❌ Test images not found: {test_images_dir}")
        return {"success": False, "error": f"Test images not found: {test_images_dir}"}

    # Get test images
    test_images = list(test_images_dir.glob("*.jpg")) + list(
        test_images_dir.glob("*.png")
    )
    if not test_images:
        print(f"❌ No test images found in: {test_images_dir}")
        return {"success": False, "error": "No test images found"}

    print(f"📸 Found {len(test_images)} test images")

    try:
        # Create output directories
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "full_image").mkdir(parents=True, exist_ok=True)
        (output_dir / "patches").mkdir(parents=True, exist_ok=True)

        # Import PyTorch implementation
        sys.path.insert(0, str(project_root / "src" / "sbb_b_pytorch"))
        from sbb_binarize_pytorch import SbbBinarizerPyTorch  # type: ignore

        # Initialize PyTorch binarizer
        print("\n🚀 Initializing PyTorch SBB Binarizer...")
        binarizer = SbbBinarizerPyTorch(str(pytorch_model_path))

        # Test modes
        test_modes = [("full_image", False), ("patches", True)]

        results = {
            "success": True,
            "total_images": len(test_images),
            "modes": {},
            "total_time": 0,
        }

        overall_start = time.time()

        for mode_name, use_patches in test_modes:
            print(f"\n🔄 Testing {mode_name.upper()} mode...")
            mode_results = {
                "successes": 0,
                "failures": 0,
                "times": [],
                "failed_images": [],
            }

            mode_output_dir = output_dir / mode_name

            for image_path in test_images:
                print(f"   📷 Processing: {image_path.name}")

                try:
                    # Load and process image
                    image = cv2.imread(str(image_path))
                    if image is None:
                        raise ValueError(f"Could not load image: {image_path}")

                    # Run binarization
                    start_time = time.time()
                    result = binarizer.predict(image, use_patches=use_patches)
                    process_time = time.time() - start_time

                    # Save result
                    output_filename = f"{image_path.stem}_{mode_name}.png"
                    output_path = mode_output_dir / output_filename
                    cv2.imwrite(str(output_path), result)

                    mode_results["successes"] += 1
                    mode_results["times"].append(process_time)
                    print(f"      ✅ Success ({process_time:.2f}s)")

                except Exception as e:
                    mode_results["failures"] += 1
                    mode_results["failed_images"].append(str(image_path.name))
                    print(f"      ❌ Failed: {e}")

            # Calculate mode statistics
            if mode_results["times"]:
                mode_results["avg_time"] = sum(mode_results["times"]) / len(
                    mode_results["times"]
                )
                mode_results["total_time"] = sum(mode_results["times"])
            else:
                mode_results["avg_time"] = 0
                mode_results["total_time"] = 0

            results["modes"][mode_name] = mode_results
            results["total_time"] += mode_results["total_time"]

            print(f"\n📊 {mode_name.upper()} mode results:")
            print(f"   ✅ Successes: {mode_results['successes']}/{len(test_images)}")
            print(f"   ❌ Failures: {mode_results['failures']}")
            print(f"   ⏱️  Average time: {mode_results['avg_time']:.2f}s")
            print(f"   ⏱️  Total time: {mode_results['total_time']:.2f}s")

        overall_time = time.time() - overall_start
        results["overall_time"] = overall_time

        # Final summary
        print(f"\n" + "=" * 60)
        print("📊 PYTORCH TEST SUMMARY")
        print("=" * 60)

        total_successes = sum(mode["successes"] for mode in results["modes"].values())
        total_tests = len(test_images) * len(test_modes)

        print(f"🎯 Overall success rate: {total_successes}/{total_tests}")
        print(f"⏱️  Total processing time: {results['total_time']:.2f}s")
        print(f"⏱️  Total execution time: {overall_time:.2f}s")
        print(f"📁 Results saved to: {output_dir}")

        # Detailed mode comparison
        for mode_name, mode_data in results["modes"].items():
            print(f"\n🔍 {mode_name.upper()} mode:")
            print(f"   Success rate: {mode_data['successes']}/{len(test_images)}")
            print(f"   Average time: {mode_data['avg_time']:.2f}s")

        if any(mode["failures"] > 0 for mode in results["modes"].values()):
            results["success"] = False

        return results

    except Exception as e:
        print(f"❌ PyTorch test failed: {e}")
        import traceback

        traceback.print_exc()
        return {"success": False, "error": str(e)}


def test_pytorch_single(
    image_path, output_dir=None, use_patches=True, pytorch_model_path=None
):
    """
    Test a single image with the PyTorch implementation

    Args:
        image_path: Path to the image to test
        output_dir: Directory to save results
        use_patches: Whether to use patch-based processing
        pytorch_model_path: Path to the PyTorch model file

    Returns:
        bool: True if successful, False otherwise
    """
    print(f"\n🧪 Testing single image with PyTorch SBB Binarizer")
    print(f"📷 Image: {image_path}")
    print(f"🔄 Mode: {'Patches' if use_patches else 'Full image'}")

    try:
        # Setup paths
        if output_dir is None:
            output_dir = project_root / "output" / "pytorch_test" / "single"
        if pytorch_model_path is None:
            pytorch_model_path = (
                project_root / "output" / "pytorch_models" / "sbb-binarize.pth"
            )

        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Import PyTorch implementation
        sys.path.insert(0, str(project_root / "src" / "sbb_b_pytorch"))
        from sbb_binarize_pytorch import SbbBinarizerPyTorch  # type: ignore

        # Initialize and test PyTorch binarizer
        print("\n🚀 Initializing PyTorch SBB Binarizer...")
        binarizer = SbbBinarizerPyTorch(str(pytorch_model_path))

        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        print("📊 Running binarization...")
        start_time = time.time()
        result = binarizer.predict(image, use_patches=use_patches)
        process_time = time.time() - start_time

        # Save result
        mode_str = "patches" if use_patches else "full"
        output_path = Path(output_dir) / f"pytorch_result_{mode_str}.png"
        cv2.imwrite(str(output_path), result)

        print(f"✅ PyTorch test completed successfully!")
        print(f"⏱️  Processing time: {process_time:.2f}s")
        print(f"📄 Result saved: {output_path}")
        return True

    except Exception as e:
        print(f"❌ PyTorch test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_tensorflow_single_both_modes(image_path=None, output_dir=None):
    """
    Test TensorFlow implementation on a single image with both full and patches modes

    Args:
        image_path: Path to test image (defaults to first test image)
        output_dir: Directory to save results (defaults to output/tensorflow_test/single)

    Returns:
        bool: Success status
    """
    print(f"\n🧪 Testing single image with TensorFlow SBB Binarizer (BOTH MODES)")

    try:
        # Setup paths
        if output_dir is None:
            output_dir = project_root / "output" / "tensorflow_test" / "single"
        if image_path is None:
            test_images_dir = project_root / "data" / "test_images"
            test_images = list(test_images_dir.glob("*.jpg")) + list(
                test_images_dir.glob("*.png")
            )
            if not test_images:
                raise ValueError("No test images found")
            image_path = test_images[0]

        print(f"📷 Image: {image_path}")
        print(f"🔄 Testing both full image and patches modes")

        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Get shared TensorFlow binarizer instance
        binarizer = get_tensorflow_binarizer()

        modes_to_test = [("full", False), ("patches", True)]
        overall_success = True

        for mode_name, patches_mode in modes_to_test:
            print(f"\n📊 Running {mode_name} mode...")
            start_time = time.time()
            result = binarizer.run(image_path=str(image_path), use_patches=patches_mode)
            process_time = time.time() - start_time

            # Save result
            output_path = Path(output_dir) / f"tensorflow_result_{mode_name}.png"
            cv2.imwrite(str(output_path), result)
            print(f"   ✅ {mode_name.title()} mode: {process_time:.2f}s")
            print(f"   📄 Saved: {output_path}")

        # Note: Don't cleanup here as binarizer might be reused

        print(f"\n✅ TensorFlow single test (both modes) completed!")
        print(f"📁 Results saved to: {output_dir}")
        return True

    except Exception as e:
        print(f"❌ TensorFlow test failed: {e}")
        import traceback

        traceback.print_exc()
        return False


def test_pytorch_single_both_modes(
    image_path=None, output_dir=None, pytorch_model_path=None
):
    """
    Test PyTorch implementation on a single image with both full and patches modes

    Args:
        image_path: Path to test image (defaults to first test image)
        output_dir: Directory to save results (defaults to output/pytorch_test/single)
        pytorch_model_path: Path to the PyTorch model file

    Returns:
        bool: Success status
    """
    print(f"\n🧪 Testing single image with PyTorch SBB Binarizer (BOTH MODES)")

    try:
        # Setup paths
        if output_dir is None:
            output_dir = project_root / "output" / "pytorch_test" / "single"
        if pytorch_model_path is None:
            pytorch_model_path = (
                project_root / "output" / "pytorch_models" / "sbb-binarize.pth"
            )
        if image_path is None:
            test_images_dir = project_root / "data" / "test_images"
            test_images = list(test_images_dir.glob("*.jpg")) + list(
                test_images_dir.glob("*.png")
            )
            if not test_images:
                raise ValueError("No test images found")
            image_path = test_images[0]

        print(f"📷 Image: {image_path}")
        print(f"🔄 Testing both full image and patches modes")

        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # Import PyTorch implementation
        sys.path.insert(0, str(project_root / "src" / "sbb_b_pytorch"))
        from sbb_binarize_pytorch import SbbBinarizerPyTorch  # type: ignore

        # Initialize PyTorch binarizer
        print("\n🚀 Initializing PyTorch SBB Binarizer...")
        binarizer = SbbBinarizerPyTorch(str(pytorch_model_path))

        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        modes_to_test = [("full", False), ("patches", True)]
        overall_success = True

        for mode_name, patches_mode in modes_to_test:
            print(f"\n📊 Running {mode_name} mode...")
            start_time = time.time()
            result = binarizer.predict(image, use_patches=patches_mode)
            process_time = time.time() - start_time

            # Save result
            output_path = Path(output_dir) / f"pytorch_result_{mode_name}.png"
            cv2.imwrite(str(output_path), result)
            print(f"   ✅ {mode_name.title()} mode: {process_time:.2f}s")
            print(f"   📄 Saved: {output_path}")

        print(f"\n✅ PyTorch single test (both modes) completed!")
        print(f"📁 Results saved to: {output_dir}")
        return True

    except Exception as e:
        print(f"❌ PyTorch test failed: {e}")
        import traceback

        traceback.print_exc()
        return False
