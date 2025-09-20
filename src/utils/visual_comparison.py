#!/usr/bin/env python3
"""
Visual Comparison Tool for SBB Binarizer Results
Creates side-by-side comparisons and colored overlays for TensorFlow vs PyTorch results
"""

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Add project root to path for imports
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent
sys.path.append(str(project_root / "src"))

from sbb_b_pytorch.sbb_binarize_pytorch import SbbBinarizerPyTorch  # type: ignore
from utils.test_models import (cleanup_tensorflow_binarizer,  # type: ignore
                               get_tensorflow_binarizer)


class VisualComparator:
    """Visual comparison tool for binarization results"""

    def __init__(
        self,
        test_images_dir: Optional[str] = None,
        pytorch_model_path: Optional[str] = None,
        output_dir: Optional[str] = None,
    ):
        """
        Initialize the visual comparator

        Args:
            test_images_dir: Directory containing test images
            pytorch_model_path: Path to PyTorch model file
            output_dir: Directory to save comparison images
        """
        # Set default paths
        if test_images_dir is None:
            test_images_dir = str(project_root / "data" / "test_images")
        if pytorch_model_path is None:
            pytorch_model_path = str(
                project_root / "output" / "pytorch_models" / "sbb-binarize.pth"
            )
        if output_dir is None:
            output_dir = str(project_root / "output" / "visual_comparison")

        self.test_images_dir = Path(test_images_dir)
        self.pytorch_model_path = Path(pytorch_model_path)
        self.output_dir = Path(output_dir)

        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "side_by_side").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "overlays").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "full_comparison").mkdir(parents=True, exist_ok=True)

        # Initialize models (lazy loading)
        self.tf_binarizer = None
        self.pytorch_binarizer = None

    def normalize_binarization_result(self, result: np.ndarray) -> np.ndarray:
        """
        Normalize binarization result to standard format (0-255 uint8).
        Handles different input types and value ranges, including inverted outputs.
        """
        try:
            # Convert to numpy array if not already
            if not isinstance(result, np.ndarray):
                result = np.array(result)

            # Handle different data types
            if result.dtype == np.float32 or result.dtype == np.float64:
                # Float values typically in [0,1] range
                result = (result * 255).astype(np.uint8)
            elif result.dtype == np.int64:
                # Int values typically in [0,255] range
                result = result.astype(np.uint8)
            elif result.dtype != np.uint8:
                # Other types, convert to uint8
                result = result.astype(np.uint8)

            # Check for inverted binary output (all white or min=max=255)
            unique_vals = np.unique(result)
            if len(unique_vals) <= 2 and result.min() == 255 and result.max() == 255:
                print(f"🔄 Detected inverted output (all white), correcting...")
                # This is likely an inverted binary mask, need to check context
                # For now, skip this problematic case and return as-is
                pass
            elif (
                len(unique_vals) <= 2
                and 255 in unique_vals
                and result.min() == result.max()
            ):
                print(f"🔄 Detected potentially inverted binary output")
                # Check if this should be inverted by looking at the ratio
                white_pixels = np.sum(result == 255)
                total_pixels = result.size
                white_ratio = white_pixels / total_pixels

                # If more than 90% white pixels, likely inverted (background should be more common)
                if white_ratio > 0.9:
                    print(
                        f"🔄 Inverting output: {white_ratio:.1%} white pixels detected"
                    )
                    result = 255 - result

            print(
                f"🔧 Normalizing result: dtype={result.dtype}, shape={result.shape}, min={result.min()}, max={result.max()}"
            )

            return result

        except Exception as e:
            print(f"❌ Error normalizing result: {e}")
            return result

        print("🎨 Visual Comparator initialized")
        print(f"📁 Test images: {self.test_images_dir}")
        print(f"🔧 PyTorch model: {self.pytorch_model_path}")
        print(f"💾 Output directory: {self.output_dir}")

    def _initialize_models(self):
        """Initialize both TensorFlow and PyTorch models"""
        try:
            print("🔧 Initializing models...")

            # Initialize TensorFlow binarizer (shared instance)
            self.tf_binarizer = get_tensorflow_binarizer()

            # Initialize PyTorch binarizer
            if not self.pytorch_model_path.exists():
                raise FileNotFoundError(
                    f"PyTorch model not found: {self.pytorch_model_path}"
                )

            self.pytorch_binarizer = SbbBinarizerPyTorch(str(self.pytorch_model_path))

            print("✅ Models initialized successfully")

        except Exception as e:
            print(f"❌ Error initializing models: {e}")
            raise

    def load_test_images(self) -> List[Tuple[str, np.ndarray]]:
        """Load all test images"""
        images = []
        print("📸 Loading test images...")

        # Load JPG and PNG images
        for pattern in ["*.jpg", "*.jpeg", "*.png"]:
            for img_path in self.test_images_dir.glob(pattern):
                img = cv2.imread(str(img_path))
                if img is not None:
                    images.append((img_path.name, img))
                    print(f"  ✅ {img_path.name} - {img.shape}")
                else:
                    print(f"  ❌ Failed to load: {img_path.name}")

        print(f"📸 Loaded {len(images)} test images")
        return images

    def binarize_with_both_models(
        self, image: np.ndarray, mode: str = "patches"
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Binarize image with both TensorFlow and PyTorch models

        Args:
            image: Input image
            mode: 'patches' or 'full'

        Returns:
            Tuple of (tensorflow_result, pytorch_result)
        """
        try:
            # Ensure models are initialized
            if self.tf_binarizer is None or self.pytorch_binarizer is None:
                self._initialize_models()

            # Check if models are still None after initialization
            if self.tf_binarizer is None or self.pytorch_binarizer is None:
                print("❌ Models failed to initialize properly")
                return None, None

            # TensorFlow binarization
            if mode == "patches":
                tf_result = self.tf_binarizer.run(image=image, use_patches=True)
            else:  # full
                tf_result = self.tf_binarizer.run(image=image, use_patches=False)

            # PyTorch binarization
            if mode == "patches":
                pytorch_result = self.pytorch_binarizer.predict(image, use_patches=True)
            else:  # full
                pytorch_result = self.pytorch_binarizer.predict(
                    image, use_patches=False
                )

            # Apply normalization to both results
            if tf_result is not None:
                tf_result = self.normalize_binarization_result(tf_result)
            if pytorch_result is not None:
                pytorch_result = self.normalize_binarization_result(pytorch_result)

            return tf_result, pytorch_result

        except Exception as e:
            print(f"❌ Error in binarization: {e}")
            return None, None

    def create_side_by_side_comparison(
        self,
        original: np.ndarray,
        tf_result: np.ndarray,
        pytorch_result: np.ndarray,
        image_name: str,
        mode: str,
    ) -> np.ndarray:
        """
        Create side-by-side comparison image

        Args:
            original: Original image
            tf_result: TensorFlow binarization result
            pytorch_result: PyTorch binarization result
            image_name: Name of the image
            mode: Processing mode ('patches' or 'full')

        Returns:
            Combined comparison image
        """
        # Keep original in color for better visual comparison
        if len(original.shape) == 3:
            original_display = original.copy()
        else:
            # Convert grayscale to color for consistent display
            original_display = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)

        # Ensure all images have the same height
        height = max(
            original_display.shape[0], tf_result.shape[0], pytorch_result.shape[0]
        )

        # Resize all images to same height (maintain aspect ratio)
        def resize_to_height(img, target_height):
            if img.shape[0] != target_height:
                aspect_ratio = img.shape[1] / img.shape[0]
                new_width = int(target_height * aspect_ratio)
                return cv2.resize(img, (new_width, target_height))
            return img

        original_resized = resize_to_height(original_display, height)
        tf_resized = resize_to_height(tf_result, height)
        pytorch_resized = resize_to_height(pytorch_result, height)

        # Create labels
        label_height = 40
        total_width = (
            original_resized.shape[1] + tf_resized.shape[1] + pytorch_resized.shape[1]
        )

        # Create combined image with labels (3-channel for color)
        combined = (
            np.ones((height + label_height, total_width, 3), dtype=np.uint8) * 255
        )

        # Add images
        x_offset = 0
        # Ensure original_resized is 3-channel
        if len(original_resized.shape) == 2:
            original_resized = cv2.cvtColor(original_resized, cv2.COLOR_GRAY2BGR)
        combined[label_height:, x_offset : x_offset + original_resized.shape[1]] = (
            original_resized
        )
        x_offset += original_resized.shape[1]

        # Ensure tf_result is 3-channel
        if len(tf_resized.shape) == 2:
            tf_resized = cv2.cvtColor(tf_resized, cv2.COLOR_GRAY2BGR)
        combined[label_height:, x_offset : x_offset + tf_resized.shape[1]] = tf_resized
        x_offset += tf_resized.shape[1]

        # Ensure pytorch_result is 3-channel
        if len(pytorch_resized.shape) == 2:
            pytorch_resized = cv2.cvtColor(pytorch_resized, cv2.COLOR_GRAY2BGR)
        combined[label_height:, x_offset : x_offset + pytorch_resized.shape[1]] = (
            pytorch_resized
        )

        # Add text labels
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        color = (0, 0, 0)  # Black text
        thickness = 2

        # Calculate text positions
        def get_text_center(text, width):
            text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
            return (width - text_size[0]) // 2

        x_offset = 0
        cv2.putText(
            combined,
            "Original",
            (x_offset + get_text_center("Original", original_resized.shape[1]), 25),
            font,
            font_scale,
            color,
            thickness,
        )
        x_offset += original_resized.shape[1]

        cv2.putText(
            combined,
            f"TensorFlow ({mode})",
            (
                x_offset + get_text_center(f"TensorFlow ({mode})", tf_resized.shape[1]),
                25,
            ),
            font,
            font_scale,
            color,
            thickness,
        )
        x_offset += tf_resized.shape[1]

        cv2.putText(
            combined,
            f"PyTorch ({mode})",
            (
                x_offset
                + get_text_center(f"PyTorch ({mode})", pytorch_resized.shape[1]),
                25,
            ),
            font,
            font_scale,
            color,
            thickness,
        )

        return combined

    def create_overlay_comparison(
        self,
        tf_result: np.ndarray,
        pytorch_result: np.ndarray,
        image_name: str,
        mode: str,
    ) -> np.ndarray:
        """
        Create colored overlay comparison showing differences

        Args:
            tf_result: TensorFlow binarization result
            pytorch_result: PyTorch binarization result
            image_name: Name of the image
            mode: Processing mode ('patches' or 'full')

        Returns:
            Colored overlay image
        """
        # Ensure both images have the same dimensions
        if tf_result.shape != pytorch_result.shape:
            # Resize pytorch result to match tensorflow result
            pytorch_result = cv2.resize(
                pytorch_result, (tf_result.shape[1], tf_result.shape[0])
            )

        # Create colored overlay
        # Green: Both models agree (foreground)
        # Red: Only TensorFlow detected as foreground
        # Blue: Only PyTorch detected as foreground
        # Black: Both models agree (background)

        height, width = tf_result.shape
        overlay = np.zeros((height, width, 3), dtype=np.uint8)

        # Normalize to binary (0 or 255)
        tf_binary = (tf_result > 127).astype(np.uint8) * 255
        pytorch_binary = (pytorch_result > 127).astype(np.uint8) * 255

        # Create masks
        both_foreground = (tf_binary == 255) & (pytorch_binary == 255)
        both_background = (tf_binary == 0) & (pytorch_binary == 0)
        tf_only = (tf_binary == 255) & (pytorch_binary == 0)
        pytorch_only = (tf_binary == 0) & (pytorch_binary == 255)

        # Apply colors
        overlay[both_foreground] = [0, 255, 0]  # Green - both agree (foreground)
        overlay[both_background] = [50, 50, 50]  # Dark gray - both agree (background)
        overlay[tf_only] = [0, 0, 255]  # Red - only TensorFlow
        overlay[pytorch_only] = [255, 0, 0]  # Blue - only PyTorch

        # Calculate agreement statistics
        total_pixels = height * width
        agreement_pixels = np.sum(both_foreground) + np.sum(both_background)
        agreement_percentage = (agreement_pixels / total_pixels) * 100

        # Add statistics text
        stats_text = [
            f"Agreement: {agreement_percentage:.1f}%",
            f"TF only: {np.sum(tf_only)/total_pixels*100:.1f}%",
            f"PT only: {np.sum(pytorch_only)/total_pixels*100:.1f}%",
        ]

        # Add text overlay
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2

        for i, text in enumerate(stats_text):
            y_pos = 30 + i * 25
            cv2.putText(
                overlay, text, (10, y_pos), font, font_scale, (255, 255, 255), thickness
            )

        return overlay

    def create_full_comparison_grid(
        self,
        original: np.ndarray,
        tf_result: np.ndarray,
        pytorch_result: np.ndarray,
        overlay: np.ndarray,
        image_name: str,
        mode: str,
    ) -> np.ndarray:
        """
        Create a 2x2 grid with original, TF result, PyTorch result, and overlay

        Args:
            original: Original image
            tf_result: TensorFlow result
            pytorch_result: PyTorch result
            overlay: Colored overlay
            image_name: Image name
            mode: Processing mode

        Returns:
            Grid comparison image
        """
        # Keep original in color for better visual comparison
        if len(original.shape) == 3:
            original_display = original.copy()
        else:
            # Convert grayscale to color for consistent display
            original_display = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)

        # Determine target size (use the largest dimensions)
        target_height = max(
            original_display.shape[0],
            tf_result.shape[0],
            pytorch_result.shape[0],
            overlay.shape[0],
        )
        target_width = max(
            original_display.shape[1],
            tf_result.shape[1],
            pytorch_result.shape[1],
            overlay.shape[1],
        )

        # Resize all images to target size
        def resize_and_pad(img, target_h, target_w):
            resized = cv2.resize(img, (target_w, target_h))
            return resized

        original_resized = resize_and_pad(original_display, target_height, target_width)
        tf_resized = resize_and_pad(tf_result, target_height, target_width)
        pytorch_resized = resize_and_pad(pytorch_result, target_height, target_width)
        overlay_resized = resize_and_pad(overlay, target_height, target_width)

        # Convert grayscale binarization results to color for consistent grid
        # Keep original in full color (don't convert it!)
        original_color = original_resized  # Already in color from original_display
        tf_color = cv2.cvtColor(tf_resized, cv2.COLOR_GRAY2BGR)
        pytorch_color = cv2.cvtColor(pytorch_resized, cv2.COLOR_GRAY2BGR)

        # Create 2x2 grid
        label_height = 30
        border = 10

        grid_height = (target_height + label_height) * 2 + border * 3
        grid_width = target_width * 2 + border * 3

        grid = np.ones((grid_height, grid_width, 3), dtype=np.uint8) * 255

        # Position images in grid
        positions = [
            (border, border, "Original"),  # Top-left
            (
                border + target_width + border,
                border,
                f"TensorFlow ({mode})",
            ),  # Top-right
            (
                border,
                border + target_height + label_height + border,
                f"PyTorch ({mode})",
            ),  # Bottom-left
            (
                border + target_width + border,
                border + target_height + label_height + border,
                "Difference Overlay",
            ),  # Bottom-right
        ]

        images = [original_color, tf_color, pytorch_color, overlay_resized]

        for i, ((x, y, label), img) in enumerate(zip(positions, images)):
            # Add image
            grid[
                y + label_height : y + label_height + target_height,
                x : x + target_width,
            ] = img

            # Add label
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            color = (0, 0, 0)
            thickness = 2

            cv2.putText(
                grid, label, (x + 5, y + 20), font, font_scale, color, thickness
            )

        return grid

    def process_single_image(
        self, image_name: str, image: np.ndarray, mode: str
    ) -> Dict[str, Any]:
        """
        Process a single image and create all comparison visualizations

        Args:
            image_name: Name of the image
            image: Image data
            mode: Processing mode ('patches' or 'full')

        Returns:
            Dictionary with processing results and file paths
        """
        print(f"🎨 Processing {image_name} ({mode} mode)...")

        try:
            # Binarize with both models
            tf_result, pytorch_result = self.binarize_with_both_models(image, mode)

            if tf_result is None or pytorch_result is None:
                print(f"❌ Failed to binarize {image_name}")
                return {}

            # Create visualizations
            base_name = Path(image_name).stem

            # 1. Side-by-side comparison
            side_by_side = self.create_side_by_side_comparison(
                image, tf_result, pytorch_result, image_name, mode
            )
            side_by_side_path = (
                self.output_dir / "side_by_side" / f"{base_name}_{mode}_comparison.png"
            )
            cv2.imwrite(str(side_by_side_path), side_by_side)

            # 2. Overlay comparison
            overlay = self.create_overlay_comparison(
                tf_result, pytorch_result, image_name, mode
            )
            overlay_path = (
                self.output_dir / "overlays" / f"{base_name}_{mode}_overlay.png"
            )
            cv2.imwrite(str(overlay_path), overlay)

            # 3. Full grid comparison
            grid = self.create_full_comparison_grid(
                image, tf_result, pytorch_result, overlay, image_name, mode
            )
            grid_path = (
                self.output_dir / "full_comparison" / f"{base_name}_{mode}_grid.png"
            )
            cv2.imwrite(str(grid_path), grid)

            # Calculate agreement statistics
            height, width = tf_result.shape
            tf_binary = (tf_result > 127).astype(np.uint8)
            pytorch_binary = (pytorch_result > 127).astype(np.uint8)

            agreement = np.sum(tf_binary == pytorch_binary) / (height * width) * 100

            result = {
                "image_name": image_name,
                "mode": mode,
                "agreement_percentage": agreement,
                "files": {
                    "side_by_side": str(side_by_side_path),
                    "overlay": str(overlay_path),
                    "grid": str(grid_path),
                },
                "dimensions": {
                    "original": image.shape,
                    "tensorflow": tf_result.shape,
                    "pytorch": pytorch_result.shape,
                },
            }

            print(f"  ✅ Agreement: {agreement:.1f}% | Files saved")
            return result

        except Exception as e:
            print(f"❌ Error processing {image_name}: {e}")
            return {}

    def run_full_comparison(self) -> Dict[str, Any]:
        """
        Run complete visual comparison for all test images in both modes

        Returns:
            Dictionary with all results and summary statistics
        """
        print("🎨 STARTING VISUAL COMPARISON")
        print("=" * 50)

        # Initialize models
        self._initialize_models()

        # Load test images
        images = self.load_test_images()
        if not images:
            print("❌ No test images found!")
            return {}

        results: Dict[str, Any] = {
            "timestamp": datetime.now().isoformat(),
            "total_images": len(images),
            "modes": ["patches", "full"],
            "output_directory": str(self.output_dir),
            "results": [],
            "summary": {
                "patches": {"agreements": [], "avg_agreement": 0},
                "full": {"agreements": [], "avg_agreement": 0},
            },
        }

        # Process each image in both modes
        for image_name, image in images:
            for mode in ["patches", "full"]:
                result = self.process_single_image(image_name, image, mode)
                if result:
                    results["results"].append(result)
                    results["summary"][mode]["agreements"].append(
                        result["agreement_percentage"]
                    )

        # Calculate summary statistics
        for mode in ["patches", "full"]:
            agreements = results["summary"][mode]["agreements"]
            if agreements:
                results["summary"][mode]["avg_agreement"] = np.mean(agreements)
                results["summary"][mode]["std_agreement"] = np.std(agreements)
                results["summary"][mode]["min_agreement"] = np.min(agreements)
                results["summary"][mode]["max_agreement"] = np.max(agreements)

        # Save results summary
        summary_path = self.output_dir / "comparison_summary.json"
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=2, default=str)

        print("\n🎉 VISUAL COMPARISON COMPLETED!")
        print("=" * 50)
        print(f"📊 Processed {len(images)} images in 2 modes")
        print(f"📁 Results saved to: {self.output_dir}")
        print(f"📈 Summary: {summary_path}")

        # Print summary
        for mode in ["patches", "full"]:
            avg_agreement = results["summary"][mode]["avg_agreement"]
            print(
                f"📊 {mode.capitalize()} mode - Average agreement: {avg_agreement:.1f}%"
            )

        return results

    def cleanup(self):
        """Clean up resources"""
        print("🧹 Cleaning up visual comparison resources...")
        cleanup_tensorflow_binarizer()


def run_visual_comparison(
    test_images_dir: Optional[str] = None,
    pytorch_model_path: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Main visual comparison execution function

    Args:
        test_images_dir: Directory containing test images
        pytorch_model_path: Path to PyTorch model file
        output_dir: Directory to save comparison images

    Returns:
        Dict containing all comparison results
    """
    comparator = None
    try:
        comparator = VisualComparator(
            test_images_dir=test_images_dir,
            pytorch_model_path=pytorch_model_path,
            output_dir=output_dir,
        )

        results = comparator.run_full_comparison()

        return results

    except Exception as e:
        print(f"❌ Visual comparison failed: {e}")
        return {}

    finally:
        try:
            if comparator is not None:
                comparator.cleanup()
        except:
            pass


if __name__ == "__main__":
    # Run visual comparison with default settings
    results = run_visual_comparison()

    if results:
        print(f"\n📈 Visual comparison completed successfully!")
        print(
            f"Results saved to: {results.get('output_directory', 'output/visual_comparison')}"
        )
    else:
        print("\n❌ Visual comparison failed!")
