# 📈 Deep Learning for Sequential Data: RNNs, 1D CNNs & Hybrid Models for Stock Price Forecasting

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![Domain](https://img.shields.io/badge/Domain-Time%20Series%20%2F%20FinTech-blueviolet)
![Type](https://img.shields.io/badge/Type-Academic%20Project-orange)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

> A comparative study of sequential deep learning architectures — vanilla RNN, LSTM, GRU, 1D CNN, and CNN-LSTM hybrid models — applied to multivariate stock price forecasting with systematic performance benchmarking.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Architectures Compared](#-architectures-compared)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results & Analysis](#-results--analysis)
- [Key Findings](#-key-findings)
- [Technologies](#-technologies)
- [Report](#-report)
- [License](#-license)

---

## 🔍 Overview

Time series prediction remains one of the most practically relevant applications of deep learning. This project performs a **systematic architectural comparison** for multi-step stock price forecasting using:

- **Recurrent architectures**: Vanilla RNN, LSTM, GRU
- **Convolutional architecture**: 1D CNN for local temporal pattern extraction
- **Hybrid architecture**: CNN-LSTM (convolutional feature extraction → recurrent sequence modeling)

All models are trained and evaluated under identical conditions to produce fair, reproducible benchmarks. The project targets both **single-step** and **multi-step** ahead prediction.

---

## 🏗️ Architectures Compared

### 🔁 Recurrent Models
| Model | Key Mechanism | Handles Long-term? |
|---|---|---|
| Vanilla RNN | Simple hidden state | ❌ Vanishing gradient |
| LSTM | Cell state + 3 gates | ✅ Yes |
| GRU | 2 gates (simpler LSTM) | ✅ Yes |

### 📉 1D CNN
```
Input Sequence  →  Conv1D(64, kernel=3)  →  ReLU  →  MaxPool
                →  Conv1D(128, kernel=3) →  ReLU  →  Flatten
                →  Dense(64)  →  Output
```

### 🔀 Hybrid CNN-LSTM
```
Input Sequence  →  Conv1D blocks (local feature extraction)
                →  LSTM layers (temporal dependencies)
                →  Dense Output
```

---

## 📊 Dataset

| Attribute | Detail |
|---|---|
| Source | Yahoo Finance / Kaggle Stock Dataset |
| Stocks | S&P 500 / individual tickers |
| Features | Open, High, Low, Close, Volume (OHLCV) |
| Time Range | Multi-year historical data |
| Sequence Length | 60 time steps (look-back window) |
| Prediction Horizon | 1-day and 5-day ahead |

**Preprocessing:**
- MinMaxScaler normalization to [0, 1]
- Sliding window sequence construction
- Train/Val/Test split: 70/15/15 (chronological, no leakage)

---

## 📂 Project Structure

```
📦 sequential-dl-stock-forecasting/
├── 📄 README.md
├── 📓 report.pdf                        # Full academic report
├── 🐍 src/
│   ├── models/
│   │   ├── rnn_vanilla.py               # Vanilla RNN
│   │   ├── lstm_model.py                # LSTM
│   │   ├── gru_model.py                 # GRU
│   │   ├── cnn_1d.py                    # 1D CNN
│   │   └── cnn_lstm_hybrid.py           # Hybrid model
│   ├── data_preprocessing.py            # Feature engineering & windowing
│   ├── train.py                         # Unified training script
│   ├── evaluate.py                      # RMSE, MAE, MAPE computation
│   └── utils/
│       ├── data_loader.py               # Yahoo Finance data fetching
│       └── visualize.py                 # Prediction vs actual plots
├── 📊 results/
│   ├── predictions/                     # CSV files of model predictions
│   └── plots/                           # Forecast vs ground truth graphs
└── 📋 requirements.txt
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Arslan-MIT/sequential-dl-stock-forecasting.git
cd sequential-dl-stock-forecasting

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**requirements.txt includes:**
```
torch>=2.0.0
numpy>=1.24.0
pandas>=2.0.0
yfinance>=0.2.0
scikit-learn>=1.2.0
matplotlib>=3.7.0
tqdm>=4.65.0
```

---

## 🚀 Usage

### Download & Preprocess Data
```bash
python src/data_preprocessing.py --ticker AAPL --start 2018-01-01 --end 2023-12-31
```

### Train a Specific Model
```bash
# LSTM
python src/train.py --model lstm --seq_len 60 --epochs 100 --lr 0.001

# Hybrid CNN-LSTM
python src/train.py --model cnn_lstm --seq_len 60 --epochs 100

# 1D CNN
python src/train.py --model cnn_1d --seq_len 60 --epochs 80
```

### Evaluate & Compare All Models
```bash
python src/evaluate.py --compare_all --results_dir ./results/
```

---

## 📊 Results & Analysis

| Model | RMSE | MAE | MAPE (%) |
|---|---|---|---|
| Vanilla RNN | — | — | — |
| LSTM | — | — | — |
| GRU | — | — | — |
| 1D CNN | — | — | — |
| CNN-LSTM Hybrid | — | — | — |

> 📌 Detailed results with prediction plots are available in `report.pdf`.

---

## 💡 Key Findings

- ✅ **LSTM and GRU** both outperformed Vanilla RNN substantially due to better long-range dependency capture
- ✅ **1D CNN** was surprisingly competitive for short look-back windows, with faster training time
- ✅ **CNN-LSTM hybrid** achieved the best overall performance by combining local pattern extraction (CNN) with long-term memory (LSTM)
- ✅ **GRU** matched LSTM accuracy while training ~20% faster — preferred for resource-constrained settings
- ✅ Multi-step ahead predictions degraded significantly across all models — an open challenge in financial forecasting
- ⚠️ Models capture **trend**, but struggle with **sudden market shocks** (events not in historical data)

---

## 🛠️ Technologies

| Tool | Purpose |
|---|---|
| **PyTorch** | Model building & training |
| **yfinance** | Stock data fetching |
| **Pandas** | Data manipulation |
| **scikit-learn** | Normalization & metrics |
| **Matplotlib** | Forecast visualization |

---

## ⚠️ Disclaimer

> This project is purely academic. The models and results presented here are **not** intended as financial advice. Stock market prediction is inherently uncertain and models trained on historical data cannot reliably predict future prices.

---

## 📄 Report

The full academic report (`report.pdf`) includes:
- Background on sequential deep learning architectures
- Feature engineering and windowing strategies
- Complete benchmark tables and training curves
- Qualitative analysis of forecast plots
- Limitations and future research directions

---

## 📜 License

This project is intended for **academic and educational use only**.  
© 2025 Muhammad Arslan — MS Artificial Intelligence, University of Management and Technology, Lahore.  
Redistribution or commercial use without explicit permission is not permitted.
