#!/usr/bin/env python3
"""
Benchmark Results Visualization Tool
Creates comprehensive charts and plots for SBB Binarizer performance analysis
"""

import json
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt  # type: ignore
import numpy as np
import seaborn as sns

# Set style for better-looking plots
plt.style.use("seaborn-v0_8")
sns.set_palette("husl")

# Add project root to path for imports
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent
sys.path.append(str(project_root / "src"))


class BenchmarkVisualizer:
    """
    Creates comprehensive visualizations for SBB Binarizer benchmark results
    """

    def __init__(
        self,
        benchmark_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
        figsize: Tuple[int, int] = (12, 8),
        dpi: int = 300,
    ):
        """
        Initialize the benchmark visualizer

        Args:
            benchmark_dir: Directory containing benchmark results
            output_dir: Directory to save visualization outputs
            figsize: Default figure size for plots
            dpi: DPI for saved figures
        """
        # Set default paths
        if benchmark_dir is None:
            benchmark_dir = str(project_root / "output" / "benchmark")
        if output_dir is None:
            output_dir = str(project_root / "output" / "benchmark_visualizations")

        self.benchmark_dir = Path(benchmark_dir)
        self.output_dir = Path(output_dir)
        self.figsize = figsize
        self.dpi = dpi

        # Create output directory
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load benchmark data
        self.summary_data = None
        self.plotting_data = None
        self.detailed_results = None

        print("📊 Benchmark Visualizer initialized")
        print(f"📁 Benchmark data: {self.benchmark_dir}")
        print(f"💾 Output directory: {self.output_dir}")

    def load_benchmark_data(self):
        """Load all benchmark data files"""
        try:
            # Load summary data
            summary_path = self.benchmark_dir / "summary.json"
            if summary_path.exists():
                with open(summary_path, "r") as f:
                    self.summary_data = json.load(f)

            # Load plotting data
            plotting_path = self.benchmark_dir / "plotting_data.json"
            if plotting_path.exists():
                with open(plotting_path, "r") as f:
                    self.plotting_data = json.load(f)

            # Load detailed results
            results_path = self.benchmark_dir / "benchmark_results.json"
            if results_path.exists():
                with open(results_path, "r") as f:
                    self.detailed_results = json.load(f)

            print("✅ Benchmark data loaded successfully")

        except Exception as e:
            print(f"❌ Error loading benchmark data: {e}")
            raise

    def create_performance_comparison_chart(self):
        """Create side-by-side performance comparison chart"""
        if not self.summary_data:
            return

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(
            "SBB Binarizer Performance Comparison: TensorFlow vs PyTorch",
            fontsize=16,
            fontweight="bold",
        )

        # 1. Execution Time Comparison (Patches Mode)
        patches_data = self.summary_data["summary_stats"]["patches_mode"]
        labels = ["TensorFlow", "PyTorch"]
        times_patches = [patches_data["tf_mean"], patches_data["pytorch_mean"]]
        times_patches_std = [patches_data["tf_std"], patches_data["pytorch_std"]]

        bars1 = ax1.bar(
            labels,
            times_patches,
            yerr=times_patches_std,
            capsize=2,  # Smaller caps for cleaner look
            alpha=0.8,
            color=["#ff7f0e", "#2ca02c"],
            error_kw={
                "elinewidth": 1,
                "alpha": 0.7,
            },  # Thinner, more transparent error bars
        )
        ax1.set_title("Execution Time - Patches Mode", fontweight="bold")
        ax1.set_ylabel("Time (seconds) - Lower is Better")

        # Set y-limits dynamically to accommodate large differences and text labels
        max_val = max(times_patches) + max(times_patches_std)
        ax1.set_ylim(0, max_val * 1.25)  # Increased space for text labels

        # Add value labels on bars - always position above error bars
        for bar, time, std in zip(bars1, times_patches, times_patches_std):
            height = bar.get_height()
            # Always position text above the error bar
            y_pos = height + std + max_val * 0.03

            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{time:.2f}s\n±{std:.2f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                color="black",
                fontsize=9,
            )  # 2. Execution Time Comparison (Full Mode)
        full_data = self.summary_data["summary_stats"]["full_mode"]
        times_full = [full_data["tf_mean"], full_data["pytorch_mean"]]
        times_full_std = [full_data["tf_std"], full_data["pytorch_std"]]

        bars2 = ax2.bar(
            labels,
            times_full,
            yerr=times_full_std,
            capsize=2,  # Smaller caps for cleaner look
            alpha=0.8,
            color=["#ff7f0e", "#2ca02c"],
            error_kw={
                "elinewidth": 1,
                "alpha": 0.7,
            },  # Thinner, more transparent error bars
        )
        ax2.set_title("Execution Time - Full Mode", fontweight="bold")
        ax2.set_ylabel("Time (seconds) - Lower is Better")

        # Set y-limits dynamically to accommodate differences and text labels
        max_val_full = max(times_full) + max(times_full_std)
        ax2.set_ylim(0, max_val_full * 1.25)  # Increased space for text labels

        # Add value labels on bars - always position above error bars
        for bar, time, std in zip(bars2, times_full, times_full_std):
            height = bar.get_height()
            # Always position text above the error bar
            y_pos = height + std + max_val_full * 0.03

            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                y_pos,
                f"{time:.3f}s\n±{std:.3f}",
                ha="center",
                va="bottom",
                fontweight="bold",
                color="black",
                fontsize=9,
            )

        # 3. Speedup Ratios
        speedups = [patches_data["speedup_mean"], full_data["speedup_mean"]]
        speedups_std = [patches_data["speedup_std"], full_data["speedup_std"]]
        mode_labels = ["Patches Mode", "Full Mode"]

        bars3 = ax3.bar(
            mode_labels,
            speedups,
            yerr=speedups_std,
            capsize=2,  # Smaller caps for cleaner look
            alpha=0.8,
            color=["#d62728", "#9467bd"],
            error_kw={
                "elinewidth": 1,
                "alpha": 0.7,
            },  # Thinner, more transparent error bars
        )
        ax3.set_title("PyTorch Speedup Factor", fontweight="bold")
        ax3.set_ylabel("Speedup Ratio (x times faster) - Higher is Better")
        ax3.axhline(y=1, color="black", linestyle="--", alpha=0.5, label="No speedup")
        ax3.set_ylim(0, max(speedups) * 1.2)

        # Add value labels on bars
        for bar, speedup, std in zip(bars3, speedups, speedups_std):
            height = bar.get_height()
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + std + 0.1,
                f"{speedup:.1f}x\n±{std:.1f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        # 4. Throughput Comparison
        tf_throughput = [
            patches_data["tf_throughput_mean"],
            full_data["tf_throughput_mean"],
        ]
        pytorch_throughput = [
            patches_data["pytorch_throughput_mean"],
            full_data["pytorch_throughput_mean"],
        ]

        x = np.arange(len(mode_labels))
        width = 0.35

        bars4_tf = ax4.bar(
            x - width / 2,
            np.array(tf_throughput) / 1e6,
            width,
            label="TensorFlow",
            alpha=0.8,
            color="#ff7f0e",
        )
        bars4_pt = ax4.bar(
            x + width / 2,
            np.array(pytorch_throughput) / 1e6,
            width,
            label="PyTorch",
            alpha=0.8,
            color="#2ca02c",
        )

        ax4.set_title("Throughput Comparison", fontweight="bold")
        ax4.set_ylabel("Throughput (Megapixels/second) - Higher is Better")
        ax4.set_xlabel("Processing Mode")
        ax4.set_xticks(x)
        ax4.set_xticklabels(mode_labels)
        ax4.legend()

        # Add value labels on bars with better positioning
        for bars in [bars4_tf, bars4_pt]:
            for bar in bars:
                height = bar.get_height()
                # Use adaptive positioning for throughput values
                y_offset = max(0.02 * ax4.get_ylim()[1], 0.1)
                ax4.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + y_offset,
                    f"{height:.1f}",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                    fontsize=9,
                )

        plt.tight_layout()

        # Save the plot
        output_path = self.output_dir / "performance_comparison.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        print(f"✅ Performance comparison chart saved: {output_path}")

        return fig

    def create_detailed_timing_analysis(self):
        """Create detailed timing analysis with individual image results"""
        if not self.plotting_data:
            return

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(
            "Detailed Timing Analysis by Image", fontsize=16, fontweight="bold"
        )

        # Parse data for patches and full modes
        tf_times = np.array(self.plotting_data["tensorflow_times"])
        pytorch_times = np.array(self.plotting_data["pytorch_times"])
        image_names = self.plotting_data["image_names"]
        speedup_ratios = np.array(self.plotting_data["speedup_ratios"])

        # Split data by mode (first 5 are patches, next 5 are full)
        tf_patches = tf_times[:5]
        tf_full = tf_times[5:]
        pytorch_patches = pytorch_times[:5]
        pytorch_full = pytorch_times[5:]
        speedup_patches = speedup_ratios[:5]
        speedup_full = speedup_ratios[5:]
        image_labels = [
            name.replace(".jpg", "").replace("LBr_", "") for name in image_names[:5]
        ]

        # 1. Individual Image Times - Patches Mode
        x = np.arange(len(image_labels))
        width = 0.35

        ax1.bar(
            x - width / 2,
            tf_patches,
            width,
            label="TensorFlow",
            alpha=0.8,
            color="#ff7f0e",
        )
        ax1.bar(
            x + width / 2,
            pytorch_patches,
            width,
            label="PyTorch",
            alpha=0.8,
            color="#2ca02c",
        )
        ax1.set_title("Execution Time by Image - Patches Mode", fontweight="bold")
        ax1.set_ylabel("Time (seconds) - Lower is Better")
        ax1.set_xlabel("Image")
        ax1.set_xticks(x)
        ax1.set_xticklabels(image_labels, rotation=45, ha="right")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Individual Image Times - Full Mode
        ax2.bar(
            x - width / 2,
            tf_full,
            width,
            label="TensorFlow",
            alpha=0.8,
            color="#ff7f0e",
        )
        ax2.bar(
            x + width / 2,
            pytorch_full,
            width,
            label="PyTorch",
            alpha=0.8,
            color="#2ca02c",
        )
        ax2.set_title("Execution Time by Image - Full Mode", fontweight="bold")
        ax2.set_ylabel("Time (seconds) - Lower is Better")
        ax2.set_xlabel("Image")
        ax2.set_xticks(x)
        ax2.set_xticklabels(image_labels, rotation=45, ha="right")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. Speedup by Image - Patches Mode
        bars3 = ax3.bar(image_labels, speedup_patches, alpha=0.8, color="#d62728")
        ax3.set_title("PyTorch Speedup by Image - Patches Mode", fontweight="bold")
        ax3.set_ylabel("Speedup Ratio - Higher is Better")
        ax3.set_xlabel("Image")
        ax3.tick_params(axis="x", rotation=45)
        ax3.axhline(y=1, color="black", linestyle="--", alpha=0.5)
        ax3.grid(True, alpha=0.3)

        # Add value labels
        for bar, speedup in zip(bars3, speedup_patches):
            height = bar.get_height()
            ax3.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.1,
                f"{speedup:.1f}x",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        # 4. Speedup by Image - Full Mode
        bars4 = ax4.bar(image_labels, speedup_full, alpha=0.8, color="#9467bd")
        ax4.set_title("PyTorch Speedup by Image - Full Mode", fontweight="bold")
        ax4.set_ylabel("Speedup Ratio - Higher is Better")
        ax4.set_xlabel("Image")
        ax4.tick_params(axis="x", rotation=45)
        ax4.axhline(y=1, color="black", linestyle="--", alpha=0.5)
        ax4.grid(True, alpha=0.3)

        # Add value labels
        for bar, speedup in zip(bars4, speedup_full):
            height = bar.get_height()
            ax4.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.05,
                f"{speedup:.1f}x",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        plt.tight_layout()

        # Save the plot
        output_path = self.output_dir / "detailed_timing_analysis.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        print(f"✅ Detailed timing analysis saved: {output_path}")

        return fig

    def create_correlation_analysis(self):
        """Create correlation analysis between image size and performance"""
        if not self.detailed_results or not self.plotting_data:
            return

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(
            "Performance vs Image Characteristics", fontsize=16, fontweight="bold"
        )

        # Extract data from plotting data (simpler approach)
        tf_times = np.array(self.plotting_data["tensorflow_times"])
        pytorch_times = np.array(self.plotting_data["pytorch_times"])
        image_names = self.plotting_data["image_names"]

        # Split data by mode (first 5 are patches, next 5 are full)
        tf_times_patches = tf_times[:5].tolist()
        tf_times_full = tf_times[5:].tolist()
        pytorch_times_patches = pytorch_times[:5].tolist()
        pytorch_times_full = pytorch_times[5:].tolist()

        # Get image sizes from detailed results if available
        image_sizes = []
        if "per_image" in self.detailed_results:
            per_image_data = self.detailed_results["per_image"]
            for img_name in image_names[:5]:  # Only need unique images
                if img_name in per_image_data:
                    width = per_image_data[img_name].get("width", 2000)
                    height = per_image_data[img_name].get("height", 3000)
                    pixels = width * height
                    image_sizes.append(pixels / 1e6)  # Convert to megapixels
                else:
                    # Default size if not found
                    image_sizes.append(10.0)
        else:
            # If no detailed results available, use dummy sizes
            image_sizes = [20.0, 10.0, 9.4, 5.8, 2.5]  # Dummy megapixel values

        # Get unique image names for labels
        unique_names = [
            name.replace(".jpg", "").replace("LBr_", "") for name in image_names[:5]
        ]

        # 1. TensorFlow Performance vs Image Size
        ax1.scatter(
            image_sizes,
            tf_times_patches,
            alpha=0.7,
            s=100,
            color="#ff7f0e",
            label="Patches Mode",
        )
        ax1.scatter(
            image_sizes,
            tf_times_full,
            alpha=0.7,
            s=100,
            color="#ffbb78",
            label="Full Mode",
        )

        # Add trend lines
        if len(image_sizes) > 1:
            z_patches = np.polyfit(image_sizes, tf_times_patches, 1)
            p_patches = np.poly1d(z_patches)
            z_full = np.polyfit(image_sizes, tf_times_full, 1)
            p_full = np.poly1d(z_full)

            ax1.plot(
                image_sizes, p_patches(image_sizes), "--", color="#ff7f0e", alpha=0.8
            )
            ax1.plot(image_sizes, p_full(image_sizes), "--", color="#ffbb78", alpha=0.8)

        ax1.set_title("TensorFlow Performance vs Image Size", fontweight="bold")
        ax1.set_xlabel("Image Size (Megapixels)")
        ax1.set_ylabel("Execution Time (seconds)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. PyTorch Performance vs Image Size
        ax2.scatter(
            image_sizes,
            pytorch_times_patches,
            alpha=0.7,
            s=100,
            color="#2ca02c",
            label="Patches Mode",
        )
        ax2.scatter(
            image_sizes,
            pytorch_times_full,
            alpha=0.7,
            s=100,
            color="#98df8a",
            label="Full Mode",
        )

        # Add trend lines
        if len(image_sizes) > 1:
            z_pt_patches = np.polyfit(image_sizes, pytorch_times_patches, 1)
            p_pt_patches = np.poly1d(z_pt_patches)
            z_pt_full = np.polyfit(image_sizes, pytorch_times_full, 1)
            p_pt_full = np.poly1d(z_pt_full)

            ax2.plot(
                image_sizes, p_pt_patches(image_sizes), "--", color="#2ca02c", alpha=0.8
            )
            ax2.plot(
                image_sizes, p_pt_full(image_sizes), "--", color="#98df8a", alpha=0.8
            )

        ax2.set_title("PyTorch Performance vs Image Size", fontweight="bold")
        ax2.set_xlabel("Image Size (Megapixels)")
        ax2.set_ylabel("Execution Time (seconds)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. Speedup vs Image Size
        speedup_patches = np.array(tf_times_patches) / np.array(pytorch_times_patches)
        speedup_full = np.array(tf_times_full) / np.array(pytorch_times_full)

        ax3.scatter(
            image_sizes,
            speedup_patches,
            alpha=0.7,
            s=100,
            color="#d62728",
            label="Patches Mode",
        )
        ax3.scatter(
            image_sizes,
            speedup_full,
            alpha=0.7,
            s=100,
            color="#ff9896",
            label="Full Mode",
        )
        ax3.axhline(y=1, color="black", linestyle="--", alpha=0.5, label="No speedup")

        ax3.set_title("Speedup Ratio vs Image Size", fontweight="bold")
        ax3.set_xlabel("Image Size (Megapixels)")
        ax3.set_ylabel("Speedup Ratio (x times faster)")
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Processing Mode Comparison
        processing_modes = ["Patches", "Full"]
        avg_tf_times = [np.mean(tf_times_patches), np.mean(tf_times_full)]
        avg_pytorch_times = [
            np.mean(pytorch_times_patches),
            np.mean(pytorch_times_full),
        ]
        avg_speedups = [np.mean(speedup_patches), np.mean(speedup_full)]

        x = np.arange(len(processing_modes))

        ax4_twin = ax4.twinx()

        bars1 = ax4.bar(
            x - 0.2, avg_tf_times, 0.4, label="TensorFlow", alpha=0.8, color="#ff7f0e"
        )
        bars2 = ax4.bar(
            x + 0.2, avg_pytorch_times, 0.4, label="PyTorch", alpha=0.8, color="#2ca02c"
        )
        line = ax4_twin.plot(
            x, avg_speedups, "ro-", linewidth=3, markersize=8, label="Speedup Ratio"
        )

        ax4.set_title("Average Performance by Processing Mode", fontweight="bold")
        ax4.set_xlabel("Processing Mode")
        ax4.set_ylabel("Average Execution Time (seconds)")
        ax4_twin.set_ylabel("Average Speedup Ratio")
        ax4.set_xticks(x)
        ax4.set_xticklabels(processing_modes)

        # Combine legends
        lines1, labels1 = ax4.get_legend_handles_labels()
        lines2, labels2 = ax4_twin.get_legend_handles_labels()
        ax4.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

        plt.tight_layout()

        # Save the plot
        output_path = self.output_dir / "correlation_analysis.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        print(f"✅ Correlation analysis saved: {output_path}")

        return fig

    def create_system_performance_summary(self):
        """Create a comprehensive system performance summary dashboard"""
        if not self.summary_data:
            return

        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

        # Main title
        fig.suptitle(
            "SBB Binarizer: Comprehensive Performance Analysis Dashboard",
            fontsize=20,
            fontweight="bold",
            y=0.95,
        )

        # System info text
        system_info = self.summary_data["system_info"]
        overall_stats = self.summary_data["summary_stats"]["overall"]

        ax_info = fig.add_subplot(gs[0, :2])
        ax_info.axis("off")

        info_text = f"""
System Information:
• Platform: {system_info['platform']}
• Python: {system_info['python_version']}
• CPU Cores: {system_info['cpu_count']}
• Memory: {system_info['memory_total_gb']} GB total, {system_info['memory_available_gb']} GB available
• GPU: {system_info['gpu_name']} ({system_info['gpu_memory_gb']} GB)

Overall Performance:
• Images Tested: {overall_stats['total_images_tested']}
• Total Benchmarks: {overall_stats['total_benchmarks']}
• Average Speedup: {overall_stats['average_speedup']:.1f}x
• Total Time Saved: {overall_stats['total_time_saved']:.1f} seconds
• Performance Category: {overall_stats['performance_category'].upper()}
        """

        ax_info.text(
            0.05,
            0.95,
            info_text,
            transform=ax_info.transAxes,
            fontsize=12,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8),
        )

        # Performance metrics gauges
        patches_data = self.summary_data["summary_stats"]["patches_mode"]
        full_data = self.summary_data["summary_stats"]["full_mode"]

        # Speedup gauge for patches mode
        ax_gauge1 = fig.add_subplot(gs[0, 2])
        self._create_speedup_gauge(
            ax_gauge1,
            patches_data["speedup_mean"],
            "Patches Mode Speedup",
            max_speedup=12,
        )

        # Speedup gauge for full mode
        ax_gauge2 = fig.add_subplot(gs[0, 3])
        self._create_speedup_gauge(
            ax_gauge2, full_data["speedup_mean"], "Full Mode Speedup", max_speedup=5
        )

        # Time comparison bars
        ax_times = fig.add_subplot(gs[1, :2])
        modes = ["Patches\nMode", "Full\nMode"]
        tf_times = [patches_data["tf_mean"], full_data["tf_mean"]]
        pytorch_times = [patches_data["pytorch_mean"], full_data["pytorch_mean"]]

        x = np.arange(len(modes))
        width = 0.35

        bars1 = ax_times.bar(
            x - width / 2,
            tf_times,
            width,
            label="TensorFlow",
            alpha=0.8,
            color="#ff7f0e",
        )
        bars2 = ax_times.bar(
            x + width / 2,
            pytorch_times,
            width,
            label="PyTorch",
            alpha=0.8,
            color="#2ca02c",
        )

        ax_times.set_title(
            "Average Execution Time Comparison", fontweight="bold", fontsize=14
        )
        ax_times.set_ylabel("Time (seconds) - Lower is Better")
        ax_times.set_xticks(x)
        ax_times.set_xticklabels(modes)
        ax_times.legend()
        ax_times.grid(True, alpha=0.3)

        # Add value labels on bars with adaptive positioning
        for bars, is_tf in zip([bars1, bars2], [True, False]):
            for bar in bars:
                height = bar.get_height()
                max_height = max(tf_times + pytorch_times)

                # Position text inside very tall bars, outside others
                if height > max_height * 0.6:
                    y_pos = height * 0.5
                    va = "center"
                    color = "white"
                else:
                    y_pos = height + max_height * 0.02
                    va = "bottom"
                    color = "black"

                ax_times.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    y_pos,
                    f"{height:.2f}s" if height > 1 else f"{height:.3f}s",
                    ha="center",
                    va=va,
                    fontweight="bold",
                    color=color,
                )

        # Throughput comparison
        ax_throughput = fig.add_subplot(gs[1, 2:])

        tf_throughput = [
            patches_data["tf_throughput_mean"] / 1e6,
            full_data["tf_throughput_mean"] / 1e6,
        ]
        pytorch_throughput = [
            patches_data["pytorch_throughput_mean"] / 1e6,
            full_data["pytorch_throughput_mean"] / 1e6,
        ]

        bars3 = ax_throughput.bar(
            x - width / 2,
            tf_throughput,
            width,
            label="TensorFlow",
            alpha=0.8,
            color="#ff7f0e",
        )
        bars4 = ax_throughput.bar(
            x + width / 2,
            pytorch_throughput,
            width,
            label="PyTorch",
            alpha=0.8,
            color="#2ca02c",
        )

        ax_throughput.set_title(
            "Throughput Comparison (Megapixels/second)", fontweight="bold", fontsize=14
        )
        ax_throughput.set_ylabel("Throughput (MP/s) - Higher is Better")
        ax_throughput.set_xticks(x)
        ax_throughput.set_xticklabels(modes)
        ax_throughput.legend()
        ax_throughput.grid(True, alpha=0.3)

        # Add value labels on bars
        for bars in [bars3, bars4]:
            for bar in bars:
                height = bar.get_height()
                ax_throughput.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + height * 0.01,
                    f"{height:.1f}",
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                )

        # Individual image performance
        if self.plotting_data:
            ax_individual = fig.add_subplot(gs[2, :])

            image_names = [
                name.replace(".jpg", "").replace("LBr_", "")
                for name in self.plotting_data["image_names"][:5]
            ]
            speedup_patches = self.plotting_data["speedup_ratios"][:5]
            speedup_full = self.plotting_data["speedup_ratios"][5:]

            x_ind = np.arange(len(image_names))

            bars5 = ax_individual.bar(
                x_ind - width / 2,
                speedup_patches,
                width,
                label="Patches Mode",
                alpha=0.8,
                color="#d62728",
            )
            bars6 = ax_individual.bar(
                x_ind + width / 2,
                speedup_full,
                width,
                label="Full Mode",
                alpha=0.8,
                color="#9467bd",
            )

            ax_individual.set_title(
                "PyTorch Speedup by Individual Image", fontweight="bold", fontsize=14
            )
            ax_individual.set_ylabel(
                "Speedup Ratio (x times faster) - Higher is Better"
            )
            ax_individual.set_xlabel("Test Images")
            ax_individual.set_xticks(x_ind)
            ax_individual.set_xticklabels(image_names, rotation=45, ha="right")
            ax_individual.axhline(y=1, color="black", linestyle="--", alpha=0.5)
            ax_individual.legend()
            ax_individual.grid(True, alpha=0.3)

            # Add value labels on bars
            for bars in [bars5, bars6]:
                for bar in bars:
                    height = bar.get_height()
                    ax_individual.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        height + 0.1,
                        f"{height:.1f}x",
                        ha="center",
                        va="bottom",
                        fontweight="bold",
                        fontsize=10,
                    )

        # Save the plot
        output_path = self.output_dir / "performance_dashboard.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        print(f"✅ Performance dashboard saved: {output_path}")

        return fig

    def _create_speedup_gauge(self, ax, speedup_value, title, max_speedup=10):
        """Create a speedup gauge visualization"""
        # Create gauge
        theta = np.linspace(0, np.pi, 100)

        # Background arc
        ax.plot(np.cos(theta), np.sin(theta), "k-", linewidth=8, alpha=0.3)

        # Speedup arc
        speedup_angle = (speedup_value / max_speedup) * np.pi
        theta_speedup = np.linspace(0, speedup_angle, 100)

        # Color based on performance
        if speedup_value >= 5:
            color = "#2ca02c"  # Green - excellent
        elif speedup_value >= 2:
            color = "#ff7f0e"  # Orange - good
        else:
            color = "#d62728"  # Red - poor

        ax.plot(np.cos(theta_speedup), np.sin(theta_speedup), color=color, linewidth=8)

        # Add needle
        needle_angle = speedup_angle
        needle_x = [0, 0.8 * np.cos(needle_angle)]
        needle_y = [0, 0.8 * np.sin(needle_angle)]
        ax.plot(needle_x, needle_y, "k-", linewidth=4)
        ax.plot(0, 0, "ko", markersize=8)

        # Add labels
        ax.text(
            0,
            -0.3,
            f"{speedup_value:.1f}x",
            ha="center",
            va="center",
            fontsize=16,
            fontweight="bold",
        )
        ax.text(0, 1.2, title, ha="center", va="center", fontsize=12, fontweight="bold")

        # Add scale markers
        for i, angle in enumerate(np.linspace(0, np.pi, 6)):
            x_mark = 0.9 * np.cos(angle)
            y_mark = 0.9 * np.sin(angle)
            ax.plot(
                [0.85 * np.cos(angle), x_mark],
                [0.85 * np.sin(angle), y_mark],
                "k-",
                linewidth=2,
            )
            ax.text(
                1.05 * np.cos(angle),
                1.05 * np.sin(angle),
                f"{i * max_speedup // 5}x",
                ha="center",
                va="center",
                fontsize=10,
            )

        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-0.5, 1.3)
        ax.set_aspect("equal")
        ax.axis("off")

    def create_readme_summary_chart(self):
        """Create a compact summary chart perfect for README headers"""
        if not self.summary_data:
            return

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        fig.suptitle(
            "SBB Binarizer: TensorFlow → PyTorch Performance Summary",
            fontsize=14,
            fontweight="bold",
            y=0.95,
        )

        # Key metrics
        patches_data = self.summary_data["summary_stats"]["patches_mode"]
        full_data = self.summary_data["summary_stats"]["full_mode"]
        overall = self.summary_data["summary_stats"]["overall"]

        # 1. Average Speedup
        speedups = [patches_data["speedup_mean"], full_data["speedup_mean"]]
        labels = ["Patches\nMode", "Full\nMode"]

        bars1 = axes[0].bar(labels, speedups, color=["#2ca02c", "#1f77b4"], alpha=0.8)
        axes[0].set_title("PyTorch Speedup", fontweight="bold", fontsize=12)
        axes[0].set_ylabel("Speedup Factor", fontsize=10)
        axes[0].axhline(y=1, color="black", linestyle="--", alpha=0.5)
        axes[0].grid(True, alpha=0.3)

        # Add value labels
        for bar, speedup in zip(bars1, speedups):
            height = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.1,
                f"{speedup:.1f}x",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=10,
            )

        # 2. Time Comparison (Log scale for better visualization)
        tf_times = [patches_data["tf_mean"], full_data["tf_mean"]]
        pytorch_times = [patches_data["pytorch_mean"], full_data["pytorch_mean"]]

        x = np.arange(len(labels))
        width = 0.35

        bars2_tf = axes[1].bar(
            x - width / 2,
            tf_times,
            width,
            label="TensorFlow",
            color="#ff7f0e",
            alpha=0.8,
        )
        bars2_pt = axes[1].bar(
            x + width / 2,
            pytorch_times,
            width,
            label="PyTorch",
            color="#2ca02c",
            alpha=0.8,
        )

        axes[1].set_title("Execution Time", fontweight="bold", fontsize=12)
        axes[1].set_ylabel("Time (seconds)", fontsize=10)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels)
        axes[1].legend(fontsize=9)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_yscale("log")  # Log scale for better visualization

        # 3. Throughput Comparison
        tf_throughput = [
            patches_data["tf_throughput_mean"] / 1e6,
            full_data["tf_throughput_mean"] / 1e6,
        ]
        pytorch_throughput = [
            patches_data["pytorch_throughput_mean"] / 1e6,
            full_data["pytorch_throughput_mean"] / 1e6,
        ]

        bars3_tf = axes[2].bar(
            x - width / 2,
            tf_throughput,
            width,
            label="TensorFlow",
            color="#ff7f0e",
            alpha=0.8,
        )
        bars3_pt = axes[2].bar(
            x + width / 2,
            pytorch_throughput,
            width,
            label="PyTorch",
            color="#2ca02c",
            alpha=0.8,
        )

        axes[2].set_title("Throughput", fontweight="bold", fontsize=12)
        axes[2].set_ylabel("Megapixels/sec", fontsize=10)
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(labels)
        axes[2].legend(fontsize=9)
        axes[2].grid(True, alpha=0.3)

        # 4. Overall Summary (Text-based)
        axes[3].axis("off")
        summary_text = f"""Performance Summary

Average Speedup: {overall['average_speedup']:.1f}x

Time Saved: {overall['total_time_saved']:.1f}s

Category: {overall['performance_category'].title()}

Images Tested: {overall['total_images_tested']}"""

        axes[3].text(
            0.05,
            0.95,
            summary_text,
            transform=axes[3].transAxes,
            fontsize=11,
            verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7),
        )

        plt.tight_layout()

        # Save the plot
        output_path = self.output_dir / "readme_summary.png"
        plt.savefig(
            output_path,
            dpi=self.dpi,
            bbox_inches="tight",
            facecolor="white",
            edgecolor="none",
        )
        print(f"✅ README summary chart saved: {output_path}")

        return fig

    def create_speedup_heatmap(self):
        """Create a heatmap matrix showing speedup for each image across processing modes"""
        if not self.plotting_data:
            return

        fig, ax = plt.subplots(figsize=(12, 8))

        # Prepare data for heatmap
        image_names = [
            name.replace(".jpg", "").replace("LBr_", "")
            for name in self.plotting_data["image_names"][:5]
        ]
        speedup_ratios = np.array(self.plotting_data["speedup_ratios"])

        # Reshape data: patches mode (first 5) and full mode (next 5)
        speedup_patches = speedup_ratios[:5]
        speedup_full = speedup_ratios[5:]

        # Create matrix for heatmap
        heatmap_data = np.array([speedup_patches, speedup_full])
        mode_labels = ["Patches Mode", "Full Mode"]

        # Create heatmap
        im = ax.imshow(
            heatmap_data, cmap="RdYlGn", aspect="auto", interpolation="nearest"
        )

        # Set ticks and labels
        ax.set_xticks(np.arange(len(image_names)))
        ax.set_yticks(np.arange(len(mode_labels)))
        ax.set_xticklabels(image_names, rotation=45, ha="right")
        ax.set_yticklabels(mode_labels)

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label("PyTorch Speedup Factor (x)", rotation=270, labelpad=20)

        # Add text annotations
        for i in range(len(mode_labels)):
            for j in range(len(image_names)):
                text = ax.text(
                    j,
                    i,
                    f"{heatmap_data[i, j]:.1f}x",
                    ha="center",
                    va="center",
                    color="black",
                    fontweight="bold",
                )

        ax.set_title(
            "PyTorch Speedup Heatmap by Image and Processing Mode",
            fontsize=14,
            fontweight="bold",
            pad=20,
        )
        ax.set_xlabel("Image", fontsize=12)
        ax.set_ylabel("Processing Mode", fontsize=12)

        plt.tight_layout()

        # Save the plot
        output_path = self.output_dir / "speedup_heatmap.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        print(f"✅ Speedup heatmap saved: {output_path}")

        return fig

    def create_efficiency_radar_chart(self):
        """Create a radar chart comparing multiple efficiency metrics"""
        if not self.summary_data:
            return

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection="polar"))

        # Define metrics for radar chart
        metrics = [
            "Speed\n(Patches)",
            "Speed\n(Full)",
            "Throughput\n(Patches)",
            "Throughput\n(Full)",
            "Consistency\n(Patches)",
            "Consistency\n(Full)",
        ]

        patches_data = self.summary_data["summary_stats"]["patches_mode"]
        full_data = self.summary_data["summary_stats"]["full_mode"]

        # Normalize values to 0-10 scale for radar chart
        tf_values = [
            10 / patches_data["tf_mean"],  # Speed (inverse of time)
            10 / full_data["tf_mean"],
            patches_data["tf_throughput_mean"] / 1e6,  # Throughput in MP/s
            full_data["tf_throughput_mean"] / 1e6,
            10 / (1 + patches_data["tf_cv"]),  # Consistency (inverse of CV)
            10 / (1 + full_data["tf_cv"]),
        ]

        pytorch_values = [
            10 / patches_data["pytorch_mean"],
            10 / full_data["pytorch_mean"],
            patches_data["pytorch_throughput_mean"] / 1e6,
            full_data["pytorch_throughput_mean"] / 1e6,
            10 / (1 + patches_data["pytorch_cv"]),
            10 / (1 + full_data["pytorch_cv"]),
        ]

        # Normalize to 0-10 scale
        max_val = max(max(tf_values), max(pytorch_values))
        tf_values = [v / max_val * 10 for v in tf_values]
        pytorch_values = [v / max_val * 10 for v in pytorch_values]

        # Compute angle for each metric
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        tf_values += tf_values[:1]  # Complete the circle
        pytorch_values += pytorch_values[:1]
        angles += angles[:1]

        # Plot radar chart
        ax.plot(
            angles, tf_values, "o-", linewidth=2, label="TensorFlow", color="#ff7f0e"
        )
        ax.fill(angles, tf_values, alpha=0.25, color="#ff7f0e")
        ax.plot(
            angles, pytorch_values, "o-", linewidth=2, label="PyTorch", color="#2ca02c"
        )
        ax.fill(angles, pytorch_values, alpha=0.25, color="#2ca02c")

        # Add metric labels
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=10)
        ax.set_ylim(0, 10)
        ax.set_title(
            "Performance Efficiency Radar Chart\n(Larger area = Better performance)",
            fontsize=14,
            fontweight="bold",
            pad=30,
        )
        ax.legend(loc="upper right", bbox_to_anchor=(0.1, 0.1))
        ax.grid(True)

        plt.tight_layout()

        # Save the plot
        output_path = self.output_dir / "efficiency_radar_chart.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        print(f"✅ Efficiency radar chart saved: {output_path}")

        return fig

    def create_throughput_waterfall(self):
        """Create a waterfall chart showing throughput improvements"""
        if not self.summary_data:
            return

        fig, ax = plt.subplots(figsize=(12, 8))

        patches_data = self.summary_data["summary_stats"]["patches_mode"]
        full_data = self.summary_data["summary_stats"]["full_mode"]

        # Data for waterfall (convert to MP/s)
        tf_patches_throughput = patches_data["tf_throughput_mean"] / 1e6
        pytorch_patches_throughput = patches_data["pytorch_throughput_mean"] / 1e6
        tf_full_throughput = full_data["tf_throughput_mean"] / 1e6
        pytorch_full_throughput = full_data["pytorch_throughput_mean"] / 1e6

        categories = ["TF Patches", "PyTorch\nPatches", "TF Full", "PyTorch\nFull"]
        values = [
            tf_patches_throughput,
            pytorch_patches_throughput,
            tf_full_throughput,
            pytorch_full_throughput,
        ]
        colors = ["#ff7f0e", "#2ca02c", "#ff7f0e", "#2ca02c"]

        # Create waterfall effect
        bars = ax.bar(categories, values, color=colors, alpha=0.8, edgecolor="black")

        # Add improvement arrows and percentages
        improvements = [
            (pytorch_patches_throughput - tf_patches_throughput)
            / tf_patches_throughput
            * 100,
            (pytorch_full_throughput - tf_full_throughput) / tf_full_throughput * 100,
        ]

        # Add arrows showing improvements
        ax.annotate(
            "",
            xy=(1, pytorch_patches_throughput),
            xytext=(0, tf_patches_throughput),
            arrowprops=dict(arrowstyle="->", lw=2, color="green"),
        )
        ax.annotate(
            "",
            xy=(3, pytorch_full_throughput),
            xytext=(2, tf_full_throughput),
            arrowprops=dict(arrowstyle="->", lw=2, color="green"),
        )

        # Add improvement percentages
        ax.text(
            0.5,
            max(tf_patches_throughput, pytorch_patches_throughput) + 5,
            f"+{improvements[0]:.0f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            color="green",
            fontsize=12,
        )
        ax.text(
            2.5,
            max(tf_full_throughput, pytorch_full_throughput) + 2,
            f"+{improvements[1]:.0f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
            color="green",
            fontsize=12,
        )

        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height + 0.5,
                f"{value:.1f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        ax.set_title(
            "Throughput Waterfall: TensorFlow vs PyTorch Improvements",
            fontsize=14,
            fontweight="bold",
        )
        ax.set_ylabel("Throughput (Megapixels/second)", fontsize=12)
        ax.set_xlabel("Framework and Processing Mode", fontsize=12)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save the plot
        output_path = self.output_dir / "throughput_waterfall.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        print(f"✅ Throughput waterfall saved: {output_path}")

        return fig

    def create_time_savings_chart(self):
        """Create a chart showing cumulative time savings over multiple processing sessions"""
        if not self.summary_data:
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        patches_data = self.summary_data["summary_stats"]["patches_mode"]
        full_data = self.summary_data["summary_stats"]["full_mode"]

        # Simulate processing different numbers of images
        image_counts = np.array([1, 5, 10, 25, 50, 100, 250, 500, 1000])

        # Calculate cumulative time savings
        time_saved_patches = (
            patches_data["total_time_saved"] * image_counts / 5
        )  # Scale by image count
        time_saved_full = full_data["total_time_saved"] * image_counts / 5

        # Plot 1: Cumulative time savings
        ax1.plot(
            image_counts,
            time_saved_patches,
            "o-",
            linewidth=3,
            markersize=8,
            color="#d62728",
            label="Patches Mode",
        )
        ax1.plot(
            image_counts,
            time_saved_full,
            "s-",
            linewidth=3,
            markersize=8,
            color="#9467bd",
            label="Full Mode",
        )
        ax1.fill_between(
            image_counts, 0, time_saved_patches, alpha=0.3, color="#d62728"
        )
        ax1.fill_between(image_counts, 0, time_saved_full, alpha=0.3, color="#9467bd")

        ax1.set_title(
            "Cumulative Time Savings vs Number of Images Processed",
            fontsize=12,
            fontweight="bold",
        )
        ax1.set_xlabel("Number of Images Processed", fontsize=11)
        ax1.set_ylabel("Time Saved (seconds)", fontsize=11)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        ax1.set_xscale("log")

        # Plot 2: Cost savings (assuming $0.10 per compute hour)
        cost_per_hour = 0.10  # dollars
        cost_saved_patches = time_saved_patches / 3600 * cost_per_hour
        cost_saved_full = time_saved_full / 3600 * cost_per_hour

        ax2.bar(
            np.arange(len(image_counts)) - 0.2,
            cost_saved_patches,
            0.4,
            label="Patches Mode",
            color="#d62728",
            alpha=0.8,
        )
        ax2.bar(
            np.arange(len(image_counts)) + 0.2,
            cost_saved_full,
            0.4,
            label="Full Mode",
            color="#9467bd",
            alpha=0.8,
        )

        ax2.set_title(
            "Estimated Cost Savings\n(@ $0.10/compute hour)",
            fontsize=12,
            fontweight="bold",
        )
        ax2.set_xlabel("Processing Volume", fontsize=11)
        ax2.set_ylabel("Cost Saved ($)", fontsize=11)
        ax2.set_xticks(np.arange(len(image_counts)))
        ax2.set_xticklabels([f"{count}" for count in image_counts], rotation=45)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save the plot
        output_path = self.output_dir / "time_savings_chart.png"
        plt.savefig(output_path, dpi=self.dpi, bbox_inches="tight")
        print(f"✅ Time savings chart saved: {output_path}")

        return fig

    def create_all_visualizations(self):
        """Create all visualization charts"""
        print("🎨 STARTING BENCHMARK VISUALIZATION")
        print("=" * 50)

        # Load data first
        self.load_benchmark_data()

        if not self.summary_data:
            print("❌ No benchmark data found!")
            return

        # Create all visualizations
        figures = []

        print("📊 Creating performance comparison chart...")
        figures.append(self.create_performance_comparison_chart())

        print("📊 Creating detailed timing analysis...")
        figures.append(self.create_detailed_timing_analysis())

        print("📊 Creating correlation analysis...")
        figures.append(self.create_correlation_analysis())

        print("📊 Creating performance dashboard...")
        figures.append(self.create_system_performance_summary())

        print("📊 Creating compact summary for README...")
        figures.append(self.create_readme_summary_chart())

        print("🎯 Creating speedup heatmap matrix...")
        figures.append(self.create_speedup_heatmap())

        print("⚡ Creating performance efficiency radar chart...")
        figures.append(self.create_efficiency_radar_chart())

        print("🌊 Creating throughput waterfall visualization...")
        figures.append(self.create_throughput_waterfall())

        print("⏱️ Creating time savings accumulation chart...")
        figures.append(self.create_time_savings_chart())

        # Create summary report
        self.create_summary_report()

        print("\n🎉 VISUALIZATION COMPLETED!")
        print("=" * 50)
        print(f"📁 All visualizations saved to: {self.output_dir}")

        # Close all figures to free memory
        for fig in figures:
            if fig:
                plt.close(fig)

        return self.output_dir

    def create_summary_report(self):
        """Create a text summary report"""
        if not self.summary_data:
            return

        report_path = self.output_dir / "benchmark_summary_report.txt"

        with open(report_path, "w") as f:
            f.write("SBB BINARIZER PERFORMANCE ANALYSIS REPORT\n")
            f.write("=" * 50 + "\n\n")

            timestamp = self.summary_data.get("timestamp", "Unknown")
            f.write(f"Generated: {timestamp}\n\n")

            # System info
            system_info = self.summary_data["system_info"]
            f.write("SYSTEM INFORMATION:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Platform: {system_info['platform']}\n")
            f.write(f"Python Version: {system_info['python_version']}\n")
            f.write(f"CPU Cores: {system_info['cpu_count']}\n")
            f.write(f"Memory: {system_info['memory_total_gb']} GB total\n")
            f.write(
                f"GPU: {system_info['gpu_name']} ({system_info['gpu_memory_gb']} GB)\n\n"
            )

            # Overall performance
            overall = self.summary_data["summary_stats"]["overall"]
            f.write("OVERALL PERFORMANCE:\n")
            f.write("-" * 20 + "\n")
            f.write(f"Images Tested: {overall['total_images_tested']}\n")
            f.write(f"Total Benchmarks: {overall['total_benchmarks']}\n")
            f.write(f"Average Speedup: {overall['average_speedup']:.1f}x\n")
            f.write(f"Total Time Saved: {overall['total_time_saved']:.1f} seconds\n")
            f.write(
                f"Performance Category: {overall['performance_category'].upper()}\n\n"
            )

            # Detailed stats
            patches = self.summary_data["summary_stats"]["patches_mode"]
            full = self.summary_data["summary_stats"]["full_mode"]

            f.write("PATCHES MODE PERFORMANCE:\n")
            f.write("-" * 25 + "\n")
            f.write(
                f"TensorFlow Average: {patches['tf_mean']:.2f}s (±{patches['tf_std']:.2f})\n"
            )
            f.write(
                f"PyTorch Average: {patches['pytorch_mean']:.2f}s (±{patches['pytorch_std']:.2f})\n"
            )
            f.write(
                f"Speedup: {patches['speedup_mean']:.1f}x (±{patches['speedup_std']:.1f})\n"
            )
            f.write(
                f"TensorFlow Throughput: {patches['tf_throughput_mean']/1e6:.1f} MP/s\n"
            )
            f.write(
                f"PyTorch Throughput: {patches['pytorch_throughput_mean']/1e6:.1f} MP/s\n\n"
            )

            f.write("FULL MODE PERFORMANCE:\n")
            f.write("-" * 22 + "\n")
            f.write(
                f"TensorFlow Average: {full['tf_mean']:.3f}s (±{full['tf_std']:.3f})\n"
            )
            f.write(
                f"PyTorch Average: {full['pytorch_mean']:.3f}s (±{full['pytorch_std']:.3f})\n"
            )
            f.write(
                f"Speedup: {full['speedup_mean']:.1f}x (±{full['speedup_std']:.1f})\n"
            )
            f.write(
                f"TensorFlow Throughput: {full['tf_throughput_mean']/1e6:.1f} MP/s\n"
            )
            f.write(
                f"PyTorch Throughput: {full['pytorch_throughput_mean']/1e6:.1f} MP/s\n\n"
            )

            f.write("KEY FINDINGS:\n")
            f.write("-" * 13 + "\n")
            f.write(
                f"• PyTorch is {patches['speedup_mean']:.1f}x faster in patches mode\n"
            )
            f.write(f"• PyTorch is {full['speedup_mean']:.1f}x faster in full mode\n")
            f.write(
                f"• Patches mode shows higher absolute speedup but longer execution times\n"
            )
            f.write(f"• Full mode is faster overall but with lower relative speedup\n")
            f.write(
                f"• Total time saved: {overall['total_time_saved']:.1f} seconds across all tests\n"
            )

        print(f"✅ Summary report saved: {report_path}")


def create_benchmark_visualizations(
    benchmark_dir: Optional[str] = None, output_dir: Optional[str] = None
) -> Path:
    """
    Main function to create all benchmark visualizations

    Args:
        benchmark_dir: Directory containing benchmark results
        output_dir: Directory to save visualizations

    Returns:
        Path to output directory
    """
    try:
        visualizer = BenchmarkVisualizer(
            benchmark_dir=benchmark_dir, output_dir=output_dir
        )

        result = visualizer.create_all_visualizations()
        if result is None:
            return visualizer.output_dir
        return result

    except Exception as e:
        print(f"❌ Visualization creation failed: {e}")
        raise


if __name__ == "__main__":
    # Create all benchmark visualizations
    output_dir = create_benchmark_visualizations()
    print(f"\n📈 All visualizations completed!")
    print(f"Results available in: {output_dir}")
