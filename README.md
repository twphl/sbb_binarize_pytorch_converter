# SBB Binarizer PyTorch Converter

🔧 **Interactive tool for converting the SBB Binarizer component from Eynollah to PyTorch**

This project provides a toolkit for converting the binarizer model and code component from the [Eynollah project](https://github.com/qurator-spk/eynollah/) of the SBB (Staatsbibliothek zu Berlin) from TensorFlow to PyTorch format, with testing, benchmarking, and visualization capabilities.

## 📊 Performance Summary

![Performance Summary](output/benchmark_visualizations/readme_summary.png)

*Comprehensive performance comparison showing significant PyTorch speedup across different processing modes.*

**Note**: This comparison should be interpreted with caution as the original TensorFlow implementation from Eynollah does not currently support GPU acceleration. There is an [open GitHub issue](https://github.com/qurator-spk/eynollah/issues/123) from March 2024 regarding GPU support with no clear resolution, meaning the TensorFlow version runs only on CPU while the PyTorch version can leverage GPU acceleration when available.

## 🌟 Features

- **🔄 Model Conversion**: TensorFlow SavedModel → ONNX → PyTorch conversion pipeline
- **🔍 Model Inspection**: Analyze TensorFlow SavedModel structure and metadata
- **🧪 Testing Suite**: Test both original and converted models with validation
- **📊 Performance Benchmarking**: Compare TensorFlow vs PyTorch performance metrics
- **📈 Visualization**: Generate comprehensive benchmark reports and visual comparisons
- **🎨 Visual Analysis**: Side-by-side comparisons and overlay visualizations
- **⚙️ Interactive CLI**: User-friendly command-line interface

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (optional, for accelerated inference)

### Dependencies

Install all required packages with exact versions for reproducible builds:

```bash
pip install -r requirements.txt
```

⚠️ **Important**: Use the exact versions specified in `requirements.txt` to ensure compatibility and reproducible results. Different versions may cause conversion errors or produce different outputs.

### Core Dependencies

- **Deep Learning**: `tensorflow`, `torch`, `torchvision`
- **Model Conversion**: `tf2onnx`, `onnx`, `onnx2torch`
- **Image Processing**: `opencv-python`, `pillow`, `numpy`
- **Scientific Computing**: `scikit-learn`, `numba`
- **Visualization**: `matplotlib`, `seaborn`
- **Utilities**: `python-dotenv`, `psutils`

## 🚀 Quick Start

### 1. Prepare Your Model

**Download the SBB Binarization model** from Hugging Face:

🔗 **Model Source**: [SBB/eynollah-binarization](https://huggingface.co/SBB/eynollah-binarization)

You can download the model files manually or using git-lfs:

```bash
# Option 1: Using git-lfs (recommended)
git lfs install
git clone https://huggingface.co/SBB/eynollah-binarization data/models/sbb-binarize

# Option 2: Manual download
# Download the files from the Hugging Face page and place them in the `data/models/` directory.
```

Place your TensorFlow SavedModel in the `data/models/` directory:

```
data/
└── models/
    └── sbb-binarize/
        ├── saved_model.pb
        ├── keras_metadata.pb
        └── variables/
            ├── variables.data-00000-of-00001
            └── variables.index
```

### 2. Add Test Images

Place test images in the `data/test_images/` directory:

```
data/
└── test_images/
    ├── image1.jpg
    ├── image2.jpg
    └── ...
```

### 3. Run the Interactive Tool

```bash
cd src/
python main.py
```

This launches an interactive CLI with the following options:

- **🔍 Inspect TensorFlow model** - Analyze model structure and metadata
- **🔄 Convert TF model to PyTorch** - Perform the conversion pipeline
- **🧪 Test models** - Validate both original and converted models
- **📊 Run benchmarks** - Performance comparison between implementations
- **📈 View results** - Display benchmark summaries and statistics
- **📊 Create visualizations** - Generate performance charts and reports
- **🎨 Visual comparison** - Side-by-side and overlay analysis

## 📁 Project Structure

```
sbb_binarize_pytorch_converter/
├── src/
│   ├── main.py                     # Interactive CLI entry point
│   ├── conversion/
│   │   └── converter.py            # TF → ONNX → PyTorch conversion
│   ├── sbb_b_original/
│   │   └── sbb_binarize.py         # Original TensorFlow implementation
│   ├── sbb_b_pytorch/
│   │   └── sbb_binarize_pytorch.py # PyTorch implementation with format wrapper
│   ├── benchmark/
│   │   ├── benchmark.py            # Performance benchmarking suite
│   │   ├── benchmark_summary.py    # Results analysis and reporting
│   │   └── visualize_results.py    # Chart and graph generation
│   └── utils/
│       ├── inspector.py            # Model structure analysis
│       ├── test_models.py          # Model testing utilities
│       └── visual_comparison.py    # Visual analysis tools
├── data/
│   ├── models/                     # Input TensorFlow models
│   └── test_images/               # Test image dataset
├── output/
│   ├── pytorch_models/            # Converted PyTorch models
│   ├── benchmark/                 # Performance results
│   ├── benchmark_visualizations/  # Generated charts and reports
│   ├── tensorflow_test/           # TensorFlow test outputs
│   ├── pytorch_test/              # PyTorch test outputs
│   └── visual_comparison/         # Side-by-side comparisons
├── requirements.txt               # Python dependencies
└── README.md                     # This file
```

## 🔄 Conversion Process

The conversion pipeline consists of three stages:

### 1. TensorFlow SavedModel → ONNX
- Uses `tf2onnx` to convert the TensorFlow SavedModel
- Handles input/output format specifications
- Preserves model architecture and weights

### 2. ONNX → PyTorch
- Uses `onnx2torch` for PyTorch conversion
- Maintains computational graph structure
- Ensures weight preservation

### 3. Format Wrapper
- Implements `TransposeWrapper` class to handle NHWC ↔ NCHW format conversion
- Ensures compatibility between TensorFlow (NHWC) and PyTorch (NCHW) conventions
- Preserves model functionality across frameworks

## 🧪 Testing & Validation

### Model Testing

Both implementations are tested with:
- **Single image processing**: Individual image binarization
- **Patch-based processing**: Sliding window approach for large images
- **Full image processing**: Direct processing of entire images

### Output Validation

- **Pixel-level comparison**: Exact output matching verification
- **Visual inspection**: Side-by-side result comparison
- **Statistical analysis**: Difference metrics and correlation

## 📊 Benchmarking

### Performance Metrics

- **Processing time**: Per-image inference duration
- **Memory usage**: Peak memory consumption
- **Throughput**: Images processed per second
- **Device utilization**: CPU/GPU usage statistics

### Benchmark Reports

Generated reports include:
- **Performance comparison charts**
- **Detailed timing analysis**
- **Resource utilization graphs**
- **Statistical summaries**

## 🎨 Visualization Features

### Visual Comparisons
- **Side-by-side**: Original vs converted model outputs
- **Overlay analysis**: Difference highlighting
- **Grid layouts**: Multiple image comparisons

### Performance Charts
- **Bar charts**: Framework comparison metrics
- **Line graphs**: Performance trends
- **Scatter plots**: Correlation analysis
- **Heatmaps**: Resource utilization patterns

## ⚙️ Configuration

### Environment Variables

Create a `.env` file for custom configurations:

```bash
# Model paths
TENSORFLOW_MODEL_PATH=data/models/sbb-binarize
PYTORCH_MODEL_PATH=output/pytorch_models/sbb-binarize.pth

# Processing settings
DEFAULT_DEVICE=auto  # auto, cpu, cuda
BATCH_SIZE=1
```

### Device Selection

- **Auto**: Automatically selects CUDA if available, otherwise CPU
- **CPU**: Force CPU processing
- **CUDA**: Force GPU processing (requires CUDA-compatible device)

## 📋 Usage Examples

### Command Line Conversion

```python
from src.conversion.converter import convert_savedmodel_to_pytorch

# Convert model
pytorch_path = convert_savedmodel_to_pytorch(
    savedmodel_path="data/models/sbb-binarize",
    output_dir="output/pytorch_models",
    model_name="sbb-binarize"
)
```

### Direct Model Usage

```python
from src.sbb_b_pytorch.sbb_binarize_pytorch import SbbBinarizerPyTorch

# Load PyTorch model
binarizer = SbbBinarizerPyTorch(
    model_path="output/pytorch_models/sbb-binarize.pth",
    device="auto"
)

# Process image
result = binarizer.predict("path/to/image.jpg")
```

### Benchmarking

```python
from src.benchmark.benchmark import BenchmarkRunner

# Run performance benchmark
runner = BenchmarkRunner()
results = runner.run_full_benchmark()
```

## 🔍 Model Inspector

The inspector tool provides detailed analysis of TensorFlow SavedModels:

- **Architecture summary**: Layer structure and parameters
- **Input/output specifications**: Tensor shapes and data types
- **Metadata extraction**: Model version and configuration
- **Signature analysis**: Available serving functions

## 📈 Output Structure

### Converted Models
- **`.pth` files**: PyTorch model checkpoints with metadata
- **`.onnx` files**: Intermediate ONNX representation
- **Conversion logs**: Detailed conversion process information

### Test Results
- **Processed images**: Binarization outputs for both frameworks
- **Comparison grids**: Visual validation layouts
- **Difference maps**: Pixel-level difference visualization

### Benchmark Data
- **JSON reports**: Machine-readable performance metrics
- **Summary statistics**: Aggregated benchmark results
- **Visualization assets**: Charts and performance graphs

## � Visualization Gallery

The benchmarking system generates comprehensive visualizations to help analyze performance:

### Performance Comparison
![Performance Comparison](output/benchmark_visualizations/performance_comparison.png)
*Side-by-side comparison of execution times, speedup ratios, and throughput metrics*

### 🎯 Speedup Heatmap Matrix
![Speedup Heatmap](output/benchmark_visualizations/speedup_heatmap.png)
*Color-coded heatmap showing PyTorch speedup for each image and processing mode*

### ⚡ Performance Efficiency Radar Chart
![Efficiency Radar Chart](output/benchmark_visualizations/efficiency_radar_chart.png)
*Multi-dimensional comparison of speed, throughput, and consistency metrics*

### 🌊 Throughput Waterfall Analysis
![Throughput Waterfall](output/benchmark_visualizations/throughput_waterfall.png)
*Step-by-step throughput improvements with percentage gains*

### ⏱️ Cumulative Time & Cost Savings
![Time Savings Chart](output/benchmark_visualizations/time_savings_chart.png)
*Projected time and cost savings for different processing volumes*

### Detailed Timing Analysis
![Detailed Timing Analysis](output/benchmark_visualizations/detailed_timing_analysis.png)
*Per-image performance breakdown for both processing modes*

### Performance Dashboard
![Performance Dashboard](output/benchmark_visualizations/performance_dashboard.png)
*Comprehensive system performance overview with correlation analysis*

### Correlation Analysis
![Correlation Analysis](output/benchmark_visualizations/correlation_analysis.png)
*Statistical correlation between image properties and processing performance*

All visualizations include:
- **Clear directional indicators** ("Lower is Better" vs "Higher is Better")
- **Adaptive label positioning** for charts with large value differences
- **Statistical confidence intervals** and error bars
- **Professional formatting** suitable for reports and presentations
- **Advanced visual techniques** including heatmaps, radar charts, and waterfall diagrams

## �🐛 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**
   - Reduce batch size or switch to CPU processing
   - Use `device="cpu"` in model initialization

2. **Model Loading Errors**
   - Verify TensorFlow SavedModel structure
   - Check file permissions and paths

3. **Format Mismatch**
   - The `TransposeWrapper` handles NHWC/NCHW conversion automatically
   - Ensure input images have correct dimensions

### Debug Mode

Enable detailed logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is based on the SBB Binarization implementation from the Eynollah project. Please refer to the original project for licensing information.

## 🔗 References

- **Original Implementation**: [Eynollah SBB Binarize](https://github.com/qurator-spk/eynollah)
- **TensorFlow to ONNX**: [tf2onnx](https://github.com/onnx/tensorflow-onnx)
- **ONNX to PyTorch**: [onnx2torch](https://github.com/ENOT-AutoDL/onnx2torch)

---