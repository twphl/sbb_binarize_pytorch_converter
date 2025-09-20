#!/usr/bin/env python3
"""
Performance Benchmark: TensorFlow vs PyTorch SBB Binarizer
Compares processing speed of original TensorFlow implementation vs converted PyTorch version
Uses direct binarizer imports and handles initialization internally
"""

import os
import sys
import time
import cv2
import numpy as np
from pathlib import Path
import statistics
import json
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime
import logging

# Get project root for imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

# Import shared TensorFlow binarizer utilities
from utils.test_models import get_tensorflow_binarizer, cleanup_tensorflow_binarizer


class BenchmarkRunner:
    """Runs performance benchmarks comparing TensorFlow vs PyTorch implementations"""

    def __init__(
        self,
        test_images_dir: Optional[str] = None,
        pytorch_model_path: Optional[str] = None,
    ):

        # Setup paths
        if test_images_dir is None:
            test_images_dir = str(project_root / "data" / "test_images")
        if pytorch_model_path is None:
            pytorch_model_path = str(
                project_root / "output" / "pytorch_models" / "sbb-binarize.pth"
            )

        self.test_images_dir = Path(test_images_dir)
        self.pytorch_model_path = Path(pytorch_model_path)
        self.results: Dict[str, Any] = {}

        print("🔧 Initializing benchmarking suite...")

        # Check prerequisites
        self._check_prerequisites()

        # Initialize binarizers
        self.tf_binarizer = None
        self.pytorch_binarizer = None
        self._initialize_binarizers()

        print("✅ Benchmark suite initialized")

    def _check_prerequisites(self):
        """Check that all required files exist"""
        if not self.test_images_dir.exists():
            raise FileNotFoundError(
                f"Test images directory not found: {self.test_images_dir}"
            )

        if not self.pytorch_model_path.exists():
            raise FileNotFoundError(
                f"PyTorch model not found: {self.pytorch_model_path}"
            )

        # Check TensorFlow model
        tf_model_path = project_root / "data" / "models" / "sbb-binarize"
        if not tf_model_path.exists():
            raise FileNotFoundError(f"TensorFlow model not found: {tf_model_path}")

        # Count available test images
        test_images = list(self.test_images_dir.glob("*.jpg")) + list(
            self.test_images_dir.glob("*.png")
        )
        if not test_images:
            raise FileNotFoundError(f"No test images found in: {self.test_images_dir}")

        print(f"📁 Found {len(test_images)} test images")

    def _initialize_binarizers(self):
        """Initialize both binarizers"""
        try:
            # Initialize TensorFlow binarizer using shared utility
            print("  🔧 Initializing TensorFlow binarizer...")
            self.tf_binarizer = get_tensorflow_binarizer()

            # Initialize PyTorch binarizer directly
            print("  🔧 Initializing PyTorch binarizer...")
            from sbb_b_pytorch.sbb_binarize_pytorch import SbbBinarizerPyTorch

            self.pytorch_binarizer = SbbBinarizerPyTorch(str(self.pytorch_model_path))

        except Exception as e:
            print(f"❌ Failed to initialize binarizers: {e}")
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

    def benchmark_single_image(
        self,
        name: str,
        image: np.ndarray,
        use_patches: bool = True,
        warmup_runs: int = 2,
        benchmark_runs: int = 5,
    ) -> Dict[str, Any]:
        """Benchmark processing time for a single image with comprehensive metrics"""

        mode_str = "patches" if use_patches else "full"
        print(f"\n🏃 Benchmarking {name} ({mode_str} mode)")

        # Initialize comprehensive results structure
        results: Dict[str, Any] = {
            "image_name": name,
            "image_shape": image.shape,
            "image_size_mb": (image.nbytes / 1024 / 1024),
            "image_pixels": image.shape[0] * image.shape[1],
            "mode": mode_str,
            "use_patches": use_patches,
            "benchmark_runs": benchmark_runs,
            "warmup_runs": warmup_runs,
            "timestamp": time.time(),
            # Raw timing data
            "tf_times": [],
            "pytorch_times": [],
            # Statistical metrics
            "tf_mean": 0.0,
            "tf_std": 0.0,
            "tf_min": 0.0,
            "tf_max": 0.0,
            "tf_median": 0.0,
            "pytorch_mean": 0.0,
            "pytorch_std": 0.0,
            "pytorch_min": 0.0,
            "pytorch_max": 0.0,
            "pytorch_median": 0.0,
            # Performance metrics
            "speedup": 0.0,
            "time_saved_per_image": 0.0,
            "tf_throughput_pixels_per_sec": 0.0,
            "pytorch_throughput_pixels_per_sec": 0.0,
            "throughput_improvement": 0.0,
            # Efficiency metrics
            "tf_efficiency_score": 0.0,  # pixels per second per MB
            "pytorch_efficiency_score": 0.0,
            "memory_efficiency_ratio": 1.0,
            # Error tracking
            "tf_errors": 0,
            "pytorch_errors": 0,
            "success_rate": 0.0,
        }

        # Warmup runs (not timed)
        print("  🔥 Warming up...")
        for i in range(warmup_runs):
            try:
                if self.tf_binarizer:
                    _ = self.tf_binarizer.run(
                        image=image.copy(), use_patches=use_patches
                    )
                if self.pytorch_binarizer:
                    _ = self.pytorch_binarizer.run(
                        image=image.copy(), use_patches=use_patches
                    )
                print(f"    Warmup {i+1}/{warmup_runs} completed")
            except Exception as e:
                print(f"  ⚠️  Warmup {i+1} failed: {e}")

        # TensorFlow benchmark
        print("  📊 Benchmarking TensorFlow...")
        if self.tf_binarizer:
            for run in range(benchmark_runs):
                try:
                    start_time = time.perf_counter()
                    _ = self.tf_binarizer.run(
                        image=image.copy(), use_patches=use_patches
                    )
                    end_time = time.perf_counter()

                    run_time = end_time - start_time
                    results["tf_times"].append(run_time)
                    print(f"    Run {run+1}: {run_time:.3f}s")
                except Exception as e:
                    print(f"    ❌ TF Run {run+1} failed: {e}")
                    results["tf_errors"] += 1

        # PyTorch benchmark
        print("  📊 Benchmarking PyTorch...")
        if self.pytorch_binarizer:
            for run in range(benchmark_runs):
                try:
                    start_time = time.perf_counter()
                    _ = self.pytorch_binarizer.run(
                        image=image.copy(), use_patches=use_patches
                    )
                    end_time = time.perf_counter()

                    run_time = end_time - start_time
                    results["pytorch_times"].append(run_time)
                    print(f"    Run {run+1}: {run_time:.3f}s")
                except Exception as e:
                    print(f"    ❌ PyTorch Run {run+1} failed: {e}")
                    results["pytorch_errors"] += 1

        # Calculate comprehensive statistics
        self._calculate_comprehensive_stats(results)

        # Print summary
        print(
            f"  ✅ TensorFlow:  {results['tf_mean']:.3f}s ± {results['tf_std']:.3f}s (min: {results['tf_min']:.3f}s, max: {results['tf_max']:.3f}s)"
        )
        print(
            f"  ✅ PyTorch:     {results['pytorch_mean']:.3f}s ± {results['pytorch_std']:.3f}s (min: {results['pytorch_min']:.3f}s, max: {results['pytorch_max']:.3f}s)"
        )
        print(f"  🚀 Speedup:     {results['speedup']:.2f}x")
        print(
            f"  💾 Throughput:  TF: {results['tf_throughput_pixels_per_sec']/1e6:.1f}MP/s, PyTorch: {results['pytorch_throughput_pixels_per_sec']/1e6:.1f}MP/s"
        )
        if results["time_saved_per_image"] > 0:
            print(f"  ⏱️  Time saved:  {results['time_saved_per_image']:.3f}s per image")

        return results

    def _calculate_comprehensive_stats(self, results: Dict[str, Any]):
        """Calculate comprehensive statistical and performance metrics"""

        # Basic statistics for TensorFlow
        if results["tf_times"]:
            results["tf_mean"] = statistics.mean(results["tf_times"])
            results["tf_std"] = (
                statistics.stdev(results["tf_times"])
                if len(results["tf_times"]) > 1
                else 0.0
            )
            results["tf_min"] = min(results["tf_times"])
            results["tf_max"] = max(results["tf_times"])
            results["tf_median"] = statistics.median(results["tf_times"])

        # Basic statistics for PyTorch
        if results["pytorch_times"]:
            results["pytorch_mean"] = statistics.mean(results["pytorch_times"])
            results["pytorch_std"] = (
                statistics.stdev(results["pytorch_times"])
                if len(results["pytorch_times"]) > 1
                else 0.0
            )
            results["pytorch_min"] = min(results["pytorch_times"])
            results["pytorch_max"] = max(results["pytorch_times"])
            results["pytorch_median"] = statistics.median(results["pytorch_times"])

        # Performance metrics
        if results["tf_mean"] > 0 and results["pytorch_mean"] > 0:
            results["speedup"] = results["tf_mean"] / results["pytorch_mean"]
            results["time_saved_per_image"] = (
                results["tf_mean"] - results["pytorch_mean"]
            )

        # Throughput calculations (pixels per second)
        pixels = results["image_pixels"]
        if results["tf_mean"] > 0:
            results["tf_throughput_pixels_per_sec"] = pixels / results["tf_mean"]
        if results["pytorch_mean"] > 0:
            results["pytorch_throughput_pixels_per_sec"] = (
                pixels / results["pytorch_mean"]
            )

        # Throughput improvement
        if (
            results["tf_throughput_pixels_per_sec"] > 0
            and results["pytorch_throughput_pixels_per_sec"] > 0
        ):
            results["throughput_improvement"] = (
                results["pytorch_throughput_pixels_per_sec"]
                / results["tf_throughput_pixels_per_sec"]
            )

        # Efficiency scores (throughput per MB of image data)
        if results["image_size_mb"] > 0:
            if results["tf_throughput_pixels_per_sec"] > 0:
                results["tf_efficiency_score"] = (
                    results["tf_throughput_pixels_per_sec"] / results["image_size_mb"]
                )
            if results["pytorch_throughput_pixels_per_sec"] > 0:
                results["pytorch_efficiency_score"] = (
                    results["pytorch_throughput_pixels_per_sec"]
                    / results["image_size_mb"]
                )

        # Success rate calculation
        total_attempts = results["benchmark_runs"] * 2  # Both TF and PyTorch
        successful_runs = len(results["tf_times"]) + len(results["pytorch_times"])
        results["success_rate"] = (
            successful_runs / total_attempts if total_attempts > 0 else 0.0
        )

    def run_full_benchmark(self) -> Dict[str, Any]:
        """Run comprehensive benchmark on all test images"""

        print("🏁 STARTING COMPREHENSIVE BENCHMARK")
        print("=" * 60)

        # Initialize comprehensive results structure
        benchmark_start_time = time.time()

        # Collect system information
        system_info = self._collect_system_info()

        images = self.load_test_images()
        if not images:
            print("❌ No test images found!")
            return {}

        all_results: Dict[str, Any] = {
            # Metadata
            "benchmark_metadata": {
                "timestamp": benchmark_start_time,
                "total_images": len(images),
                "benchmark_version": "2.0",
                "modes_tested": ["patches", "full"],
                "warmup_runs": 2,
                "benchmark_runs": 5,
                "system_info": system_info,
            },
            # Raw results
            "patches_mode": [],
            "full_mode": [],
            # Aggregated statistics
            "summary": {},
            # Performance analysis
            "analysis": {
                "best_performers": {},
                "worst_performers": {},
                "scalability_analysis": {},
                "consistency_analysis": {},
            },
        }

        # Benchmark each image in both modes
        total_benchmarks = len(images) * 2  # patches + full modes
        current_benchmark = 0

        for img_name, img in images:
            print(f"\n📸 Processing {img_name} ({img.shape})")

            # Patches mode
            current_benchmark += 1
            print(f"[{current_benchmark}/{total_benchmarks}] Patches mode")
            result_patches = self.benchmark_single_image(
                img_name, img, use_patches=True
            )
            all_results["patches_mode"].append(result_patches)

            # Full image mode
            current_benchmark += 1
            print(f"[{current_benchmark}/{total_benchmarks}] Full image mode")
            result_full = self.benchmark_single_image(img_name, img, use_patches=False)
            all_results["full_mode"].append(result_full)

        # Calculate comprehensive statistics
        self.calculate_comprehensive_summary_stats(all_results)

        # Perform advanced analysis
        self._perform_advanced_analysis(all_results)

        # Add timing metadata
        all_results["benchmark_metadata"]["duration_seconds"] = (
            time.time() - benchmark_start_time
        )
        all_results["benchmark_metadata"]["completed_at"] = time.time()

        return all_results

    def _collect_system_info(self) -> Dict[str, Any]:
        """Collect system information for reproducibility"""
        import platform

        try:
            # Get processor info with fallback for Linux systems
            processor_info = platform.processor()
            if not processor_info:
                # Fallback: try to get CPU info from /proc/cpuinfo on Linux
                try:
                    with open("/proc/cpuinfo", "r") as f:
                        for line in f:
                            if line.startswith("model name"):
                                processor_info = line.split(":")[1].strip()
                                break
                except:
                    processor_info = "unknown"

            system_info = {
                "platform": platform.platform(),
                "python_version": platform.python_version(),
                "processor": processor_info,
                "architecture": platform.architecture()[0],
            }

            # Try to get additional system info
            try:
                import psutil

                system_info["cpu_count"] = str(psutil.cpu_count() or "unknown")
                system_info["memory_total_gb"] = str(
                    round(psutil.virtual_memory().total / 1024**3, 2)
                )
                system_info["memory_available_gb"] = str(
                    round(psutil.virtual_memory().available / 1024**3, 2)
                )
            except ImportError:
                import os

                system_info["cpu_count"] = str(os.cpu_count() or "unknown")
                system_info["memory_info"] = "psutil not available"

            # Try to get GPU info
            try:
                import torch

                if torch.cuda.is_available():
                    system_info["gpu_available"] = "True"
                    system_info["gpu_name"] = torch.cuda.get_device_name(0)
                    system_info["gpu_memory_gb"] = str(
                        round(
                            torch.cuda.get_device_properties(0).total_memory / 1024**3,
                            2,
                        )
                    )
                else:
                    system_info["gpu_available"] = "False"
            except:
                system_info["gpu_available"] = "unknown"

        except Exception as e:
            system_info = {"error": f"Could not collect system info: {e}"}

        return system_info

    def calculate_comprehensive_summary_stats(self, results: Dict[str, Any]):
        """Calculate comprehensive summary statistics with advanced metrics"""

        print("\n📈 CALCULATING COMPREHENSIVE SUMMARY STATISTICS")
        print("=" * 50)

        # Extract data for analysis
        patches_results = results["patches_mode"]
        full_results = results["full_mode"]

        # Calculate mode-specific summaries
        patches_summary = self._calculate_mode_summary(patches_results, "patches")
        full_summary = self._calculate_mode_summary(full_results, "full")

        results["summary"] = {
            "patches_mode": patches_summary,
            "full_mode": full_summary,
            "overall": self._calculate_overall_summary(patches_summary, full_summary),
        }

        # Print enhanced summary
        self._print_enhanced_summary(results["summary"])

    def _calculate_mode_summary(
        self, mode_results: List[Dict[str, Any]], mode_name: str
    ) -> Dict[str, Any]:
        """Calculate summary statistics for a specific mode"""

        if not mode_results:
            return {}

        # Extract metrics
        tf_times = [r["tf_mean"] for r in mode_results if r["tf_mean"] > 0]
        pytorch_times = [
            r["pytorch_mean"] for r in mode_results if r["pytorch_mean"] > 0
        ]
        speedups = [r["speedup"] for r in mode_results if r["speedup"] > 0]
        throughputs_tf = [
            r["tf_throughput_pixels_per_sec"]
            for r in mode_results
            if r["tf_throughput_pixels_per_sec"] > 0
        ]
        throughputs_pytorch = [
            r["pytorch_throughput_pixels_per_sec"]
            for r in mode_results
            if r["pytorch_throughput_pixels_per_sec"] > 0
        ]

        summary = {
            "count": len(mode_results),
            "successful_runs": len(
                [r for r in mode_results if r["success_rate"] > 0.8]
            ),
            # Time statistics
            "tf_mean": statistics.mean(tf_times) if tf_times else 0,
            "tf_std": statistics.stdev(tf_times) if len(tf_times) > 1 else 0,
            "tf_min": min(tf_times) if tf_times else 0,
            "tf_max": max(tf_times) if tf_times else 0,
            "tf_median": statistics.median(tf_times) if tf_times else 0,
            "pytorch_mean": statistics.mean(pytorch_times) if pytorch_times else 0,
            "pytorch_std": (
                statistics.stdev(pytorch_times) if len(pytorch_times) > 1 else 0
            ),
            "pytorch_min": min(pytorch_times) if pytorch_times else 0,
            "pytorch_max": max(pytorch_times) if pytorch_times else 0,
            "pytorch_median": statistics.median(pytorch_times) if pytorch_times else 0,
            # Performance metrics
            "speedup_mean": statistics.mean(speedups) if speedups else 0,
            "speedup_std": statistics.stdev(speedups) if len(speedups) > 1 else 0,
            "speedup_min": min(speedups) if speedups else 0,
            "speedup_max": max(speedups) if speedups else 0,
            "speedup_median": statistics.median(speedups) if speedups else 0,
            # Throughput metrics
            "tf_throughput_mean": (
                statistics.mean(throughputs_tf) if throughputs_tf else 0
            ),
            "pytorch_throughput_mean": (
                statistics.mean(throughputs_pytorch) if throughputs_pytorch else 0
            ),
            # Consistency metrics
            "tf_cv": (
                (statistics.stdev(tf_times) / statistics.mean(tf_times))
                if len(tf_times) > 1 and statistics.mean(tf_times) > 0
                else 0
            ),
            "pytorch_cv": (
                (statistics.stdev(pytorch_times) / statistics.mean(pytorch_times))
                if len(pytorch_times) > 1 and statistics.mean(pytorch_times) > 0
                else 0
            ),
            # Efficiency metrics
            "total_time_saved": sum(
                r["time_saved_per_image"]
                for r in mode_results
                if r["time_saved_per_image"] > 0
            ),
        }

        return summary

    def _calculate_overall_summary(
        self, patches_summary: Dict[str, Any], full_summary: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate overall benchmark summary"""

        overall = {
            "total_images_tested": patches_summary.get("count", 0),
            "total_benchmarks": (
                patches_summary.get("count", 0) + full_summary.get("count", 0)
            ),
            "average_speedup": (
                patches_summary.get("speedup_mean", 0)
                + full_summary.get("speedup_mean", 0)
            )
            / 2,
            "total_time_saved": patches_summary.get("total_time_saved", 0)
            + full_summary.get("total_time_saved", 0),
            "overall_success_rate": (
                patches_summary.get("successful_runs", 0)
                + full_summary.get("successful_runs", 0)
            )
            / (patches_summary.get("count", 1) + full_summary.get("count", 1)),
        }

        # Performance categorization
        avg_speedup = overall["average_speedup"]
        if avg_speedup > 5.0:
            overall["performance_category"] = "excellent"
        elif avg_speedup > 2.0:
            overall["performance_category"] = "good"
        elif avg_speedup > 1.2:
            overall["performance_category"] = "moderate"
        else:
            overall["performance_category"] = "minimal"

        return overall

    def _perform_advanced_analysis(self, results: Dict[str, Any]):
        """Perform advanced analysis for insights and plotting data"""

        patches_results = results["patches_mode"]
        full_results = results["full_mode"]

        analysis = results["analysis"]

        # Find best and worst performers
        if patches_results:
            analysis["best_performers"]["patches"] = max(
                patches_results, key=lambda x: x.get("speedup", 0)
            )
            analysis["worst_performers"]["patches"] = min(
                patches_results, key=lambda x: x.get("speedup", float("inf"))
            )

        if full_results:
            analysis["best_performers"]["full"] = max(
                full_results, key=lambda x: x.get("speedup", 0)
            )
            analysis["worst_performers"]["full"] = min(
                full_results, key=lambda x: x.get("speedup", float("inf"))
            )

        # Scalability analysis (performance vs image size)
        all_results = patches_results + full_results
        if all_results:
            analysis["scalability_analysis"] = {
                "correlation_size_vs_speedup": self._calculate_correlation(
                    [r["image_pixels"] for r in all_results],
                    [r["speedup"] for r in all_results if r["speedup"] > 0],
                ),
                "correlation_size_vs_time_saved": self._calculate_correlation(
                    [r["image_pixels"] for r in all_results],
                    [
                        r["time_saved_per_image"]
                        for r in all_results
                        if r["time_saved_per_image"] > 0
                    ],
                ),
            }

        # Consistency analysis
        analysis["consistency_analysis"] = {
            "patches_consistency": self._analyze_consistency(patches_results),
            "full_consistency": self._analyze_consistency(full_results),
        }

    def _calculate_correlation(
        self, x_values: List[float], y_values: List[float]
    ) -> float:
        """Calculate Pearson correlation coefficient"""
        if len(x_values) != len(y_values) or len(x_values) < 2:
            return 0.0

        try:
            import numpy as np

            correlation_matrix = np.corrcoef(x_values, y_values)
            return (
                float(correlation_matrix[0, 1])
                if not np.isnan(correlation_matrix[0, 1])
                else 0.0
            )
        except:
            return 0.0

    def _analyze_consistency(
        self, mode_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Analyze timing consistency for a mode"""

        if not mode_results:
            return {}

        # Calculate coefficient of variation for each image
        tf_cvs = []
        pytorch_cvs = []

        for result in mode_results:
            if len(result["tf_times"]) > 1:
                tf_mean = statistics.mean(result["tf_times"])
                tf_std = statistics.stdev(result["tf_times"])
                if tf_mean > 0:
                    tf_cvs.append(tf_std / tf_mean)

            if len(result["pytorch_times"]) > 1:
                pytorch_mean = statistics.mean(result["pytorch_times"])
                pytorch_std = statistics.stdev(result["pytorch_times"])
                if pytorch_mean > 0:
                    pytorch_cvs.append(pytorch_std / pytorch_mean)

        return {
            "tf_consistency_score": 1 - statistics.mean(tf_cvs) if tf_cvs else 1.0,
            "pytorch_consistency_score": (
                1 - statistics.mean(pytorch_cvs) if pytorch_cvs else 1.0
            ),
            "tf_cv_std": statistics.stdev(tf_cvs) if len(tf_cvs) > 1 else 0,
            "pytorch_cv_std": (
                statistics.stdev(pytorch_cvs) if len(pytorch_cvs) > 1 else 0
            ),
        }

    def _print_enhanced_summary(self, summary: Dict[str, Any]):
        """Print enhanced summary with comprehensive metrics"""

        patches_summary = summary["patches_mode"]
        full_summary = summary["full_mode"]
        overall = summary["overall"]

        print(f"🔸 PATCHES MODE SUMMARY (n={patches_summary.get('count', 0)}):")
        print(
            f"  TensorFlow:  {patches_summary.get('tf_mean', 0):.3f}s ± {patches_summary.get('tf_std', 0):.3f}s (range: {patches_summary.get('tf_min', 0):.3f}-{patches_summary.get('tf_max', 0):.3f}s)"
        )
        print(
            f"  PyTorch:     {patches_summary.get('pytorch_mean', 0):.3f}s ± {patches_summary.get('pytorch_std', 0):.3f}s (range: {patches_summary.get('pytorch_min', 0):.3f}-{patches_summary.get('pytorch_max', 0):.3f}s)"
        )
        print(
            f"  Speedup:     {patches_summary.get('speedup_mean', 0):.2f}x ± {patches_summary.get('speedup_std', 0):.2f}x (range: {patches_summary.get('speedup_min', 0):.2f}-{patches_summary.get('speedup_max', 0):.2f}x)"
        )
        print(
            f"  Throughput:  TF: {patches_summary.get('tf_throughput_mean', 0)/1e6:.1f}MP/s, PyTorch: {patches_summary.get('pytorch_throughput_mean', 0)/1e6:.1f}MP/s"
        )

        print(f"\n🔸 FULL IMAGE MODE SUMMARY (n={full_summary.get('count', 0)}):")
        print(
            f"  TensorFlow:  {full_summary.get('tf_mean', 0):.3f}s ± {full_summary.get('tf_std', 0):.3f}s (range: {full_summary.get('tf_min', 0):.3f}-{full_summary.get('tf_max', 0):.3f}s)"
        )
        print(
            f"  PyTorch:     {full_summary.get('pytorch_mean', 0):.3f}s ± {full_summary.get('pytorch_std', 0):.3f}s (range: {full_summary.get('pytorch_min', 0):.3f}-{full_summary.get('pytorch_max', 0):.3f}s)"
        )
        print(
            f"  Speedup:     {full_summary.get('speedup_mean', 0):.2f}x ± {full_summary.get('speedup_std', 0):.2f}x (range: {full_summary.get('speedup_min', 0):.2f}-{full_summary.get('speedup_max', 0):.2f}x)"
        )
        print(
            f"  Throughput:  TF: {full_summary.get('tf_throughput_mean', 0)/1e6:.1f}MP/s, PyTorch: {full_summary.get('pytorch_throughput_mean', 0)/1e6:.1f}MP/s"
        )

        print(f"\n🔸 OVERALL SUMMARY:")
        print(f"  Total images tested: {overall.get('total_images_tested', 0)}")
        print(f"  Average speedup: {overall.get('average_speedup', 0):.2f}x")
        print(f"  Total time saved: {overall.get('total_time_saved', 0):.2f}s")
        print(
            f"  Performance category: {overall.get('performance_category', 'unknown').upper()}"
        )
        print(f"  Success rate: {overall.get('overall_success_rate', 0)*100:.1f}%")

    def calculate_summary_stats(self, results: Dict[str, Any]):
        """Calculate summary statistics across all benchmarks"""

        print("\n📈 CALCULATING SUMMARY STATISTICS")
        print("=" * 50)

        # Patches mode summary
        patches_tf_times = [
            r["tf_mean"] for r in results["patches_mode"] if r["tf_mean"] > 0
        ]
        patches_pytorch_times = [
            r["pytorch_mean"] for r in results["patches_mode"] if r["pytorch_mean"] > 0
        ]
        patches_speedups = [
            r["speedup"] for r in results["patches_mode"] if r["speedup"] > 0
        ]

        # Full mode summary
        full_tf_times = [r["tf_mean"] for r in results["full_mode"] if r["tf_mean"] > 0]
        full_pytorch_times = [
            r["pytorch_mean"] for r in results["full_mode"] if r["pytorch_mean"] > 0
        ]
        full_speedups = [r["speedup"] for r in results["full_mode"] if r["speedup"] > 0]

        results["summary"] = {
            "patches_mode": {
                "tf_mean": statistics.mean(patches_tf_times) if patches_tf_times else 0,
                "tf_std": (
                    statistics.stdev(patches_tf_times)
                    if len(patches_tf_times) > 1
                    else 0
                ),
                "pytorch_mean": (
                    statistics.mean(patches_pytorch_times)
                    if patches_pytorch_times
                    else 0
                ),
                "pytorch_std": (
                    statistics.stdev(patches_pytorch_times)
                    if len(patches_pytorch_times) > 1
                    else 0
                ),
                "speedup_mean": (
                    statistics.mean(patches_speedups) if patches_speedups else 0
                ),
                "speedup_std": (
                    statistics.stdev(patches_speedups)
                    if len(patches_speedups) > 1
                    else 0
                ),
            },
            "full_mode": {
                "tf_mean": statistics.mean(full_tf_times) if full_tf_times else 0,
                "tf_std": (
                    statistics.stdev(full_tf_times) if len(full_tf_times) > 1 else 0
                ),
                "pytorch_mean": (
                    statistics.mean(full_pytorch_times) if full_pytorch_times else 0
                ),
                "pytorch_std": (
                    statistics.stdev(full_pytorch_times)
                    if len(full_pytorch_times) > 1
                    else 0
                ),
                "speedup_mean": statistics.mean(full_speedups) if full_speedups else 0,
                "speedup_std": (
                    statistics.stdev(full_speedups) if len(full_speedups) > 1 else 0
                ),
            },
        }

        # Print summary
        patches_summary = results["summary"]["patches_mode"]
        full_summary = results["summary"]["full_mode"]

        print(f"🔸 PATCHES MODE SUMMARY:")
        print(
            f"  TensorFlow:  {patches_summary['tf_mean']:.3f}s ± {patches_summary['tf_std']:.3f}s"
        )
        print(
            f"  PyTorch:     {patches_summary['pytorch_mean']:.3f}s ± {patches_summary['pytorch_std']:.3f}s"
        )
        print(
            f"  Speedup:     {patches_summary['speedup_mean']:.2f}x ± {patches_summary['speedup_std']:.2f}x"
        )

        print(f"\n🔸 FULL IMAGE MODE SUMMARY:")
        print(
            f"  TensorFlow:  {full_summary['tf_mean']:.3f}s ± {full_summary['tf_std']:.3f}s"
        )
        print(
            f"  PyTorch:     {full_summary['pytorch_mean']:.3f}s ± {full_summary['pytorch_std']:.3f}s"
        )
        print(
            f"  Speedup:     {full_summary['speedup_mean']:.2f}x ± {full_summary['speedup_std']:.2f}x"
        )

    def print_detailed_results(self, results: Dict[str, Any]):
        """Print detailed benchmark results"""

        print("\n📋 DETAILED RESULTS")
        print("=" * 80)

        # Patches mode details
        print("\n🔸 PATCHES MODE RESULTS:")
        print("-" * 40)
        for result in results["patches_mode"]:
            print(
                f"{result['image_name']:20} | TF: {result['tf_mean']:.3f}s | PyTorch: {result['pytorch_mean']:.3f}s | Speedup: {result['speedup']:.2f}x"
            )

        # Full mode details
        print("\n🔸 FULL IMAGE MODE RESULTS:")
        print("-" * 40)
        for result in results["full_mode"]:
            print(
                f"{result['image_name']:20} | TF: {result['tf_mean']:.3f}s | PyTorch: {result['pytorch_mean']:.3f}s | Speedup: {result['speedup']:.2f}x"
            )

    def save_results_csv(self, results: Dict[str, Any], filename: Optional[str] = None):
        """Save benchmark results to CSV file"""

        if filename is None:
            filename = str(project_root / "output" / "benchmark_results.csv")

        try:
            import csv

            # Ensure output directory exists
            Path(filename).parent.mkdir(parents=True, exist_ok=True)

            with open(filename, "w", newline="") as csvfile:
                writer = csv.writer(csvfile)

                # Header
                writer.writerow(
                    [
                        "Image",
                        "Mode",
                        "TF_Mean(s)",
                        "TF_Std(s)",
                        "PyTorch_Mean(s)",
                        "PyTorch_Std(s)",
                        "Speedup",
                    ]
                )

                # Patches mode data
                for result in results["patches_mode"]:
                    writer.writerow(
                        [
                            result["image_name"],
                            "patches",
                            f"{result['tf_mean']:.6f}",
                            f"{result.get('tf_std', 0):.6f}",
                            f"{result['pytorch_mean']:.6f}",
                            f"{result.get('pytorch_std', 0):.6f}",
                            f"{result['speedup']:.6f}",
                        ]
                    )

                # Full mode data
                for result in results["full_mode"]:
                    writer.writerow(
                        [
                            result["image_name"],
                            "full",
                            f"{result['tf_mean']:.6f}",
                            f"{result.get('tf_std', 0):.6f}",
                            f"{result['pytorch_mean']:.6f}",
                            f"{result.get('pytorch_std', 0):.6f}",
                            f"{result['speedup']:.6f}",
                        ]
                    )

            print(f"\n💾 Results saved to: {filename}")

        except Exception as e:
            print(f"❌ Failed to save CSV: {e}")

    def save_comprehensive_results(
        self,
        results: Dict[str, Any],
        output_file: Optional[str] = None,
        save_csv: bool = False,
    ) -> None:
        """Save comprehensive benchmark results in JSON format (CSV optional)"""
        try:
            # Determine output directory
            if output_file:
                output_path = Path(output_file).parent
                csv_file = output_file
            else:
                output_path = Path("output")
                csv_file = output_path / "benchmark_results.csv"

            # Ensure output directory exists
            output_path.mkdir(parents=True, exist_ok=True)

            print("📊 Saving benchmark results...")

            # Save CSV format only if explicitly requested
            if save_csv:
                print("📊 Saving CSV format...")
                self.save_results_csv(results, str(csv_file))

            # Save JSON format for plotting/analysis (primary format)
            self._save_benchmark_json(results, output_path)

        except Exception as e:
            print(f"❌ Error saving comprehensive results: {e}")

    def _save_benchmark_json(self, results: Dict[str, Any], output_path: Path) -> None:
        """Save comprehensive benchmark results as JSON for visualization"""
        try:
            # Create benchmark subdirectory
            benchmark_dir = output_path / "benchmark"
            benchmark_dir.mkdir(parents=True, exist_ok=True)

            # Extract data from the current benchmark structure
            metadata = results.get("benchmark_metadata", {})
            patches_results = results.get("patches_mode", [])
            full_results = results.get("full_mode", [])
            summary_stats = results.get("summary", {})
            analysis_data = results.get("analysis", {})

            # Combine all per-image results
            all_image_results = []

            # Process patches mode results
            for result in patches_results:
                all_image_results.append({**result, "mode": "patches"})

            # Process full mode results
            for result in full_results:
                all_image_results.append({**result, "mode": "full"})

            # Prepare comprehensive JSON structure
            json_data = {
                "metadata": {
                    "benchmark_timestamp": datetime.now().isoformat(),
                    "total_images": metadata.get("total_images", len(patches_results)),
                    "benchmark_type": "comprehensive_comparison",
                    "version": "2.0",
                },
                "system_info": metadata.get("system_info", {}),
                "summary_statistics": summary_stats,
                "detailed_results": {
                    "per_image": all_image_results,
                    "patches_mode": patches_results,
                    "full_mode": full_results,
                    "tensorflow_stats": self._extract_tf_stats(
                        patches_results, full_results
                    ),
                    "pytorch_stats": self._extract_pytorch_stats(
                        patches_results, full_results
                    ),
                    "comparison": self._extract_comparison_stats(
                        patches_results, full_results
                    ),
                },
                "analysis": analysis_data,
                "plotting_data": {
                    "tensorflow_times": self._extract_plotting_times(
                        patches_results, full_results, "tf"
                    ),
                    "pytorch_times": self._extract_plotting_times(
                        patches_results, full_results, "pytorch"
                    ),
                    "image_names": [
                        result.get("image_name", "")
                        for result in patches_results + full_results
                    ],
                    "speedup_ratios": [
                        result.get("speedup", 1.0)
                        for result in patches_results + full_results
                    ],
                    "throughput_tensorflow": [
                        result.get("tf_throughput_pixels_per_sec", 0)
                        for result in patches_results + full_results
                    ],
                    "throughput_pytorch": [
                        result.get("pytorch_throughput_pixels_per_sec", 0)
                        for result in patches_results + full_results
                    ],
                },
            }

            # Save main results JSON
            json_path = benchmark_dir / "benchmark_results.json"
            with open(json_path, "w") as f:
                json.dump(json_data, f, indent=2, default=str)

            # Save plotting-specific JSON for easier visualization
            plotting_path = benchmark_dir / "plotting_data.json"
            with open(plotting_path, "w") as f:
                json.dump(json_data["plotting_data"], f, indent=2, default=str)

            # Save summary for quick overview
            summary_path = benchmark_dir / "summary.json"
            summary_data = {
                "timestamp": json_data["metadata"]["benchmark_timestamp"],
                "total_images": json_data["metadata"]["total_images"],
                "system_info": json_data["system_info"],
                "summary_stats": json_data["summary_statistics"],
            }
            with open(summary_path, "w") as f:
                json.dump(summary_data, f, indent=2, default=str)

            print(f"📈 JSON results saved to: {benchmark_dir}")
            print(f"   📊 Main results: {json_path.name}")
            print(f"   📈 Plotting data: {plotting_path.name}")
            print(f"   📝 Summary: {summary_path.name}")

        except Exception as e:
            print(f"❌ Error saving JSON benchmark results: {e}")

    def _extract_tf_stats(
        self, patches_results: List[Dict], full_results: List[Dict]
    ) -> Dict[str, Any]:
        """Extract TensorFlow-specific statistics"""
        all_results = patches_results + full_results
        tf_times = [r.get("tf_mean", 0) for r in all_results if r.get("tf_mean", 0) > 0]

        if not tf_times:
            return {}

        return {
            "mean_time": statistics.mean(tf_times),
            "std_time": statistics.stdev(tf_times) if len(tf_times) > 1 else 0,
            "min_time": min(tf_times),
            "max_time": max(tf_times),
            "total_runs": len(tf_times),
        }

    def _extract_pytorch_stats(
        self, patches_results: List[Dict], full_results: List[Dict]
    ) -> Dict[str, Any]:
        """Extract PyTorch-specific statistics"""
        all_results = patches_results + full_results
        pytorch_times = [
            r.get("pytorch_mean", 0)
            for r in all_results
            if r.get("pytorch_mean", 0) > 0
        ]

        if not pytorch_times:
            return {}

        return {
            "mean_time": statistics.mean(pytorch_times),
            "std_time": (
                statistics.stdev(pytorch_times) if len(pytorch_times) > 1 else 0
            ),
            "min_time": min(pytorch_times),
            "max_time": max(pytorch_times),
            "total_runs": len(pytorch_times),
        }

    def _extract_comparison_stats(
        self, patches_results: List[Dict], full_results: List[Dict]
    ) -> Dict[str, Any]:
        """Extract comparison statistics"""
        all_results = patches_results + full_results
        speedups = [
            r.get("speedup", 1.0) for r in all_results if r.get("speedup", 1.0) > 0
        ]

        if not speedups:
            return {}

        return {
            "mean_speedup": statistics.mean(speedups),
            "std_speedup": statistics.stdev(speedups) if len(speedups) > 1 else 0,
            "min_speedup": min(speedups),
            "max_speedup": max(speedups),
            "median_speedup": statistics.median(speedups),
        }

    def _extract_plotting_times(
        self, patches_results: List[Dict], full_results: List[Dict], framework: str
    ) -> List[float]:
        """Extract timing data for plotting"""
        all_results = patches_results + full_results
        time_key = (
            f"{framework}_mean"
            if framework in ["tf", "pytorch"]
            else f"{framework}_mean"
        )
        return [r.get(time_key, 0) for r in all_results]

    def cleanup(self):
        """Clean up resources"""
        print("🧹 Cleaning up benchmark resources...")
        cleanup_tensorflow_binarizer()


def run_benchmark(
    test_images_dir: Optional[str] = None,
    pytorch_model_path: Optional[str] = None,
    output_file: Optional[str] = None,
    save_csv: bool = False,
) -> Dict[str, Any]:
    """
    Main benchmark execution function

    Args:
        test_images_dir: Directory containing test images
        pytorch_model_path: Path to PyTorch model file
        output_file: Path to save results (primarily JSON format)
        save_csv: Whether to also save results in CSV format (default: False)

    Returns:
        Dict containing all benchmark results
    """

    print("🏁 SBB BINARIZER PERFORMANCE BENCHMARK")
    print("=" * 70)
    print("Comparing TensorFlow vs PyTorch implementations")
    print("Testing with all images in test_images directory")
    print()

    benchmark = None
    try:
        # Run benchmark
        benchmark = BenchmarkRunner(
            test_images_dir=test_images_dir, pytorch_model_path=pytorch_model_path
        )
        results = benchmark.run_full_benchmark()

        if results:
            # Print detailed results
            benchmark.print_detailed_results(results)

            # Save comprehensive results (JSON format by default, CSV optional)
            benchmark.save_comprehensive_results(results, output_file, save_csv)

            print("\n🎉 BENCHMARK COMPLETED!")
            print("=" * 30)

            # Final summary
            patches_speedup = results["summary"]["patches_mode"]["speedup_mean"]
            full_speedup = results["summary"]["full_mode"]["speedup_mean"]

            print(f"Average Speedup (Patches): {patches_speedup:.2f}x")
            print(f"Average Speedup (Full):    {full_speedup:.2f}x")

            if patches_speedup > 1.0:
                print("🚀 PyTorch version is faster!")
            elif patches_speedup < 1.0:
                print("🐌 TensorFlow version is faster")
            else:
                print("⚖️  Both versions have similar performance")

        return results

    except Exception as e:
        print(f"❌ Benchmark failed: {e}")
        import traceback

        traceback.print_exc()
        return {}

    finally:
        if benchmark:
            benchmark.cleanup()


def main():
    """Main benchmark execution for standalone usage"""
    results = run_benchmark()
    return results


if __name__ == "__main__":
    main()
