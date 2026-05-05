# 🚀 Turbofan Engine Remaining Useful Life (RUL) Prediction

A comprehensive machine learning project that predicts the remaining useful life of turbofan engines using deep learning and classical ML techniques. This project uses the **NASA C-MPASS FD002 dataset** and implements multiple models with an interactive Streamlit dashboard.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-success)

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Usage Guide](#usage-guide)
- [Dependencies](#dependencies)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

Predictive maintenance is critical in aerospace and industrial applications. This project implements state-of-the-art machine learning models to estimate when a turbofan engine will fail, enabling:

- **Proactive Maintenance**: Replace engines before catastrophic failure
- **Cost Optimization**: Reduce unplanned downtime and maintenance costs
- **Safety**: Enhance operational safety margins
- **Resource Planning**: Better allocation of maintenance resources

### Key Features

✅ **Multiple Models**: Linear Regression, Random Forest, and CNN-LSTM with Attention  
✅ **Interactive Dashboard**: Streamlit-based web interface for exploration and prediction  
✅ **Advanced Preprocessing**: Rolling statistics, cluster-wise normalization, and sensor denoising  
✅ **Comprehensive EDA**: Statistical analysis, correlations, and sensor trend visualization  
✅ **GPU Optimized**: Mixed precision training and tf.data pipeline optimization  
✅ **NASA Scoring**: Official NASA penalty-based evaluation metric  

## 📊 Dataset

**Source**: [NASA C-MPASS FD002](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps-dataset)

| Property | Details |
|----------|---------|
| **Dataset** | FD002 (Flight Condition 2) |
| **Engines in Training** | 259 |
| **Engines in Testing** | 100 |
| **Operational Cycles** | 192-361 cycles per engine |
| **Sensors** | 21 sensor readings |
| **Operating Settings** | 3 measurements (altitude, throttle, Mach) |
| **Features Per Record** | 26 (engine_id + cycle + 3 op_settings + 21 sensors) |

### Data Format

Space-separated, no header:
```
engine_id  cycle  op_setting_1  op_setting_2  op_setting_3  sensor_1 ... sensor_21
1          1      -0.0007       -0.0004       100.0         518.67   ... 2388.06
```

## 📁 Project Structure

```
├── app.py                          # Streamlit dashboard application
├── supervised_models.py            # Model training pipeline
├── requirements.txt                # Python dependencies
├── best_model.keras               # Pre-trained CNN-LSTM model
├── scaler.pkl                     # Fitted MinMaxScaler
├── cnn_lstm_results.json          # Training results & metrics
└── README.md                      # This file
```

## 🎨 Features

### Preprocessing Pipeline

1. **RUL Label Generation**: Calculate remaining cycles until failure
2. **MinMaxScaler**: Normalize sensor and operating setting values [0, 1]
3. **Low-Variance Sensor Removal**: Drop uninformative sensors
4. **Rolling Statistics**: Add rolling mean/std (window=5) for trend capture
5. **Cluster-Wise Normalization**: Normalize sensors per operational condition (6 clusters)

### Models Implemented

| Model | Type | Architecture | Strengths |
|-------|------|--------------|-----------|
| **Linear Regression** | Classical | Linear | Fast, interpretable baseline |
| **Random Forest** | Ensemble | 200 trees, max_depth=7 | Robust, handles non-linearity |
| **CNN-LSTM + Attention** | Deep Learning | CNN→BiLSTM→Attention→Dense | Captures temporal patterns, state-of-the-art |

### Evaluation Metrics

- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error  
- **NASA Score**: Custom penalty-based metric (lower is better)
  - Early predictions (underestimation): `exp(-d/13) - 1`
  - Late predictions (overestimation): `exp(d/10) - 1`

## 📦 Installation

### Prerequisites

- Python 3.7+
- CUDA 11.8+ (optional, for GPU acceleration)

### Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/mashalkhan00000/TurboFan-Engine-Remaining-useful-Life.git
   cd TurboFan-Engine-Remaining-useful-Life
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the NASA C-MPASS FD002 dataset**
   - Get from [Kaggle](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps-dataset)
   - Place `train_FD002.txt`, `test_FD002.txt`, and `RUL_FD002.txt` in the project root

## 🚀 Quick Start

### Train Models (Optional)

If you want to retrain the models:

```bash
python supervised_models.py
```

This will:
- Preprocess the data
- Train Linear Regression, Random Forest, and CNN-LSTM models
- Save the best model as `best_model.keras`
- Save the scaler as `scaler.pkl`
- Generate `cnn_lstm_results.json` with training metrics

### Launch the Interactive Dashboard

```bash
streamlit run app.py
```

Then:
1. Upload the three NASA data files (train, test, RUL)
2. Explore the **EDA** tab for data analysis
3. Train models in the **Supervised Models** tab
4. Visualize clusters in the **Unsupervised Models** tab
5. Make predictions on new engines in the **Predict RUL** tab

## 🧠 Model Architecture

### CNN-LSTM + Attention

```
Input (seq_len=60, n_features=14)
    ↓
Conv1D(64, kernel=3) + Conv1D(64, kernel=3)
    ↓
MaxPooling1D(2) + SpatialDropout1D(0.3)
    ↓
BiLSTM(64, return_sequences=True) + Dropout(0.3)
    ↓
BiLSTM(32, return_sequences=True) + Dropout(0.2)
    ↓
TemporalAttention (learns weighted combination)
    ↓
Dense(64) → LayerNorm → Dense(32) → Dense(1)
    ↓
Output: RUL prediction (0-130)
```

**Key Design Choices:**

- **CNN**: Captures local sensor patterns and noise reduction
- **Bidirectional LSTM**: Models forward and backward temporal dependencies
- **Attention**: Dynamically weights important time steps
- **Mixed Precision**: fp16 computation with fp32 critical layers (2× speedup)
- **Huber Loss**: Robust to outliers compared to MSE
- **Engine-level Split**: Prevents sequence leakage in validation

## 📈 Results

### Model Performance (Validation Set)

| Model | RMSE | MAE | NASA Score |
|-------|------|-----|------------|
| Linear Regression | 19.92 | 16.07 | 84,747.74 |
| Random Forest |18.6390 | 13.8038 | 126,465.16 |
| **CNN-LSTM + Attention** | 15.0529 | 12.1014 | 27,706.66 |

**Note**: CNN-LSTM uses engine-level split (stricter); LR & RF use row-level split.

### Test Set Performance (CNN-LSTM)

- **RMSE**: 14
- **MAE**: 11
- **NASA Score**: 913.24

## 📖 Usage Guide

### Dashboard Tabs

#### 1. **📊 EDA** (Exploratory Data Analysis)
- Dataset overview (row count, features, missing values)
- Raw data samples and summary statistics
- RUL distribution histogram
- Sensor trends for individual engines
- Correlation heatmap
- Top features correlated with RUL

#### 2. **🤖 Supervised Models**
- Train Linear Regression, Random Forest, and CNN-LSTM
- View training curves (loss & MAE)
- Compare model metrics
- Visualize actual vs predicted RUL
- NASA Score computation

#### 3. **🔍 Unsupervised Models**
- K-Means clustering (K=2-6)
- Hierarchical clustering
- Dendrogram visualization
- Silhouette score comparison
- PCA dimensionality reduction

#### 4. **🔮 Predict RUL**
- Upload sensor data for new engines
- Automatic preprocessing with training parameters
- Engine health status (🟢 Healthy / 🟡 Warning / 🔴 Critical)
- Optional ground truth evaluation
- Visualize predictions and download results as CSV

### Making Predictions

1. Prepare a CSV/TXT file with the same format as test_FD002.txt
2. Upload in the **Predict RUL** tab
3. Optionally provide true RUL values for evaluation
4. View predictions and health status
5. Download results

## 📚 Dependencies

```
numpy==1.26.4          # Numerical computing
pandas==2.2.2          # Data manipulation
matplotlib==3.8.4      # Visualization
seaborn==0.13.2        # Statistical visualization
streamlit==1.33.0      # Web dashboard
scipy==1.13.1          # Scientific computing
scikit-learn==1.4.2    # Classical ML models
tensorflow==2.16.1     # Deep learning
torch==2.2.2           # PyTorch (optional, for comparison)
```

## 🤝 Contributing

Contributions are welcome! Please feel free to:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🔗 References

- [NASA CMAPSS Dataset](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps-dataset)
- [Predictive Maintenance with Machine Learning](https://www.researchgate.net/publication/221621027_Predictive_Maintenance_Using_Machine_Learning)
- [Attention Mechanisms in Deep Learning](https://arxiv.org/abs/1706.03762)
- [TensorFlow Mixed Precision Training](https://www.tensorflow.org/guide/mixed_precision)

## 📧 Contact

**Author**: Mashal Khan  
**GitHub**: [@mashalkhan00000](https://github.com/mashalkhan00000)  
**Email**: Available on profile

---

**⭐ If you find this project helpful, please consider giving it a star!**
