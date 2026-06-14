# 🔬 Long-Tailed Image Classification — Data Analysis & Preparation

**IEEE SB - alrIEEEna26 ML Challenge (Improved Rework)**

## 📋 Overview

This project provides a comprehensive analysis and preparation pipeline for long-tailed image classification. The notebook focuses on **data preparation, exploration, and feature engineering** without any model training. It's designed to prepare a feature-aware training dataset that accounts for class imbalance and image characteristics.

## 🎯 Objective

Perform extensive data analysis, feature extraction, class imbalance fixing, and re-evaluation to prepare a high-quality, balanced training dataset suitable for long-tailed image classification tasks.

> ⚠️ **Note:** This notebook covers ONLY data preparation and analysis. Model training is not included.

## 📊 Key Deliverables

- ✅ Full class imbalance analysis with 10+ comprehensive visualizations
- ✅ Per-image feature extraction:
  - Brightness and contrast analysis
  - Edge detection and edge intensity
  - Entropy measures
  - Colorfulness scoring
- ✅ Class difficulty scoring based on visual characteristics
- ✅ Feature-aware class rebalancing to reduce effective imbalance
- ✅ Data quality checks and validation
- ✅ Augmentation policy recommendations
- ✅ Sampler weights for training-aware balancing
- ✅ Complete analysis report with visualizations saved

## 📚 Project Sections

### Section 1: Load Data
- Load training and test datasets from CSV files
- Convert labels to integers
- Print basic dataset statistics
- Verify image availability

### Section 2: Class Imbalance Analysis
Comprehensive visualization of class distribution including:
- Sorted bar charts of class counts
- Log-scale distribution plots
- Cumulative distribution curves
- Imbalance ratio metrics and statistics

### Section 3: Image Feature Extraction
Extract visual features from all images:
- **Brightness**: Mean pixel intensity
- **Contrast**: Standard deviation of pixel values
- **Edges**: Edge detection using Canny or Sobel operators
- **Entropy**: Image complexity measure
- **Colorfulness**: Color diversity scoring

Features are computed per-image and aggregated by class for analysis.

### Section 4: Class Difficulty Scoring
Generate class-level difficulty scores based on:
- Feature variability within classes
- Visual similarity to other classes
- Edge detection intensity
- Entropy levels

### Section 5: Feature-Aware Rebalancing
Apply rebalancing techniques that consider image characteristics:
- Oversampling of difficult, under-represented classes
- Undersampling of easy, over-represented classes
- Feature-weighted sampling strategies

### Section 6: Data Quality Checks
Validate dataset integrity:
- Missing or corrupted images
- Label consistency
- Feature distribution validation
- Outlier detection

### Section 7: Augmentation Recommendations
Suggest optimal augmentation strategies per class:
- Classes requiring more augmentation
- Recommended transformation types
- Augmentation intensity levels

### Section 8: Sampler Weights Generation
Create weighted sampling schemes for:
- Balanced mini-batch training
- Difficulty-aware weighting
- Class-specific adjustment factors

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8+
- Jupyter Notebook or JupyterLab
- 2+ GB RAM (for processing large image datasets)

### Required Dependencies
```
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-image>=0.18.0
Pillow>=8.3.0
scipy>=1.7.0
tqdm>=4.62.0
opencv-python>=4.5.0  # Optional for improved edge detection
kagglehub>=0.1.0      # For automated dataset download
```

### Installation Steps

1. **Clone or download the project:**
   ```bash
   cd /path/to/project
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-image pillow scipy tqdm opencv-python kagglehub
   ```

4. **Download the dataset:**
   - Option A: Automatic download via kagglehub (if credentials are set)
   - Option B: Manual download from [IEEE SB alrIEEEna26 ML Challenge](https://www.kaggle.com/datasets/ieeesbgehu/alrieeena26-ml-challenge-by-ieee-sb-gehu)
   - Place the dataset in the project directory

## 📂 Dataset Structure

The project expects the following directory structure:

```
IEEE/
├── ML FINAL DATASET/
│   ├── TRAIN.csv          # Training labels: ID, LABEL
│   ├── TEST.csv           # Test IDs
│   └── images/            # All image files
│       ├── img_001.jpg
│       ├── img_002.jpg
│       └── ...
├── alrleena-revised-xgboosted-model.ipynb
├── README.md
└── analysis_output/       # Auto-created; contains generated files
```

## 🚀 Usage

1. **Open the notebook:**
   ```bash
   jupyter notebook alrleena-revised-xgboosted-model.ipynb
   ```

2. **Update dataset paths** (if necessary):
   - Edit the dataset paths in Section 1 if your directory structure differs
   - The notebook attempts automatic detection; manual override available

3. **Run all cells sequentially:**
   - Each section builds on previous analysis
   - Progress bars indicate computation status
   - Output visualizations are displayed inline

4. **Review outputs:**
   - Check console output for statistics and metrics
   - Examine saved plots in the `analysis_output/` directory
   - View generated feature and weighting files

## 📁 Output Files

The notebook generates the following files in `analysis_output/`:

### Visualizations
- `plot1_bar_sorted.png` - Class distribution (sorted)
- `plot2_log_scale.png` - Log-scale class distribution
- `plot3_cumulative.png` - Cumulative distribution
- Feature distribution plots per class
- Scatter plots for feature relationships
- Heatmaps for class similarities

### Data Files
- `features.csv` - Per-image extracted features
- `class_features.csv` - Aggregated class-level statistics
- `difficulty_scores.csv` - Class difficulty rankings
- `rebalance_indices.csv` - Rebalancing strategy indices
- `sampler_weights.csv` - Weighted sampling configuration
- `augmentation_policy.json` - Recommended augmentation settings
- `analysis_report.txt` - Complete text summary of findings

## 🔍 Key Metrics

The notebook computes and reports:

- **Imbalance Ratio**: max_class_count / min_class_count
- **Effective Sample Size**: Accounts for weighted rebalancing
- **Feature Statistics**: Mean, std, min, max per feature per class
- **Class Difficulty Score**: 0-1 scale (higher = more difficult)
- **Entropy Measures**: Shannon entropy per class
- **Edge Intensity**: Mean edge pixels per class

## 🧠 Technical Highlights

- **Reproducibility**: Fixed random seed (SEED = 42)
- **Progress Tracking**: tqdm progress bars for long operations
- **Graceful Fallbacks**: Works with or without OpenCV
- **Robust Data Loading**: Automatic kagglehub + manual fallback paths
- **Memory Efficient**: Streaming computation for large datasets
- **Visualization Optimized**: High-resolution plots with clear legends

## 📖 Methodology

### Feature Extraction Pipeline
1. Load image → Convert to RGB (if needed)
2. Compute brightness (mean pixel intensity)
3. Compute contrast (pixel std deviation)
4. Detect edges (Canny algorithm with OpenCV or Sobel with PIL)
5. Calculate entropy (image complexity)
6. Score colorfulness (RGB channel diversity)
7. Aggregate features by class

### Rebalancing Strategy
- Compute class difficulty from visual features
- Score per-image difficulty based on class membership
- Weight samples inversely to class count (with feature adjustment)
- Generate new sample indices for balanced mini-batches
- Provide alternative weighting schemes

## ⚙️ Configuration

Key parameters (adjustable at top of notebook):

```python
SEED = 42                    # Reproducibility
BATCH_SIZE = 32             # For analysis batching
EDGE_THRESHOLD = 50         # Canny edge detection
ENTROPY_BINS = 10           # Histogram bins for entropy
COLORFULNESS_THRESHOLD = 50 # Color diversity cutoff
```

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| Dataset not found | Update `DATA_ROOT` path or place dataset in project directory |
| OpenCV import error | Install via `pip install opencv-python` or use PIL fallback |
| Out of memory | Reduce batch size or process in chunks (code already supports this) |
| Missing tqdm | Install via `pip install tqdm` or manually add progress bar |

## 📝 Requirements

- **Python**: 3.8 or higher
- **Memory**: 2+ GB RAM for ~100k images
- **Storage**: 1+ GB for output files and visualizations
- **Time**: 30-60 minutes depending on dataset size (with progress bars)

## 🤝 Contributing

This is a challenge submission. Contributions and suggestions are welcome!

## 📜 License

This project is part of the IEEE SB alrIEEEna26 ML Challenge.

## 📧 Contact & Support

For issues or questions about the dataset:
- Visit the [Kaggle Dataset Page](https://www.kaggle.com/datasets/ieeesbgehu/alrieeena26-ml-challenge-by-ieee-sb-gehu)
- Check the IEEE Student Branch documentation

---

**Last Updated**: 2026-06-14  
**Dataset**: IEEE SB alrIEEEna26 ML Challenge (Long-Tailed Image Classification)  
**Status**: Data Preparation ✅ | Model Training 🔄 (Not in this notebook)
