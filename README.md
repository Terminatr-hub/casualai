# 🌦️ Simplified Causal Inference for Climate Risk Assessment

A lightweight, beginner-friendly project using **Causal AI** to identify the drivers of extreme weather — no GPU required, completable in a weekend.

## 🎯 What Does This Project Do?

Uses **Bayesian Networks** and **Causal Discovery** to answer:

> **Does higher humidity _cause_ more rainfall?**

Instead of just finding correlations, we use **causal inference** to identify actual cause-and-effect relationships in weather data.

## 🧰 Tech Stack

| Tool | Purpose |
|---|---|
| **DoWhy** | Causal inference (Model → Identify → Estimate → Refute) |
| **causal-learn** | Automatic causal graph discovery (PC algorithm) |
| **pandas / numpy** | Data wrangling |
| **matplotlib** | Visualization |

All CPU-only. No GPU needed.

## 📁 Project Structure

```
climate-causal-ai/
├── data/
│   ├── download_data.py        # Data downloader (Kaggle + synthetic fallback)
│   └── weatherAUS.csv          # Dataset (after download)
├── notebooks/
│   └── 01_causal_analysis.py   # Main analysis script
├── outputs/                    # Generated results
│   ├── causal_graph_discovered.png
│   ├── correlation_heatmap.png
│   ├── variable_distributions.png
│   └── results.txt
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Set Up Environment

```bash
cd climate-causal-ai
pip install -r requirements.txt
```

### 2. Get the Data

**Option A — Kaggle dataset (recommended):**
1. Download from [Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)
2. Place `weatherAUS.csv` in the `data/` folder

**Option B — Auto-download (requires Kaggle API):**
```bash
pip install kaggle
# Set up your API token first: https://www.kaggle.com/docs/api
python data/download_data.py
```

**Option C — Synthetic data (no Kaggle needed):**
```bash
python data/download_data.py
# If Kaggle is unavailable, it auto-generates realistic synthetic data
```

### 3. Run the Analysis

```bash
python notebooks/01_causal_analysis.py
```

## 📊 What You'll See

The script runs 6 steps:

| Step | What Happens |
|---|---|
| 1. Load & Clean | Loads CSV, selects 8 variables, drops missing values |
| 2. Causal Discovery | PC algorithm finds causal edges from data |
| 3. Define DAG | Manual DAG based on meteorology + discovered graph |
| 4. Estimate ATE | Average Treatment Effect of Humidity → Rainfall |
| 5. Refutation Tests | 3 robustness checks (Random Cause, Placebo, Subset) |
| 6. Save Results | Report + correlation heatmap + distributions |

## 🔬 The Causal DAG

```
☀️ Sunshine ──→ 🌡️ Temperature ──→ 💧 Humidity ──→ 🌧️ Rainfall
                                         │              ▲
                                         ▼              │
🌬️ Pressure ──→ 💨 Wind ──────────────────────→ 🌧️ Rainfall
      │                                         ▲
      └──────────→ ☁️ Cloud ─────────────────────┘
```

## ✅ Refutation Tests Explained

| Test | What It Does | Pass If... |
|---|---|---|
| **Random Common Cause** | Adds random noise confounder | ATE stays stable |
| **Placebo Treatment** | Replaces treatment with noise | ATE drops to ~0 |
| **Data Subset** | Re-runs on 80% of data | ATE stays stable |

## 📚 Learn More

- [DoWhy Documentation](https://www.pywhy.org/dowhy/)
- [causal-learn Documentation](https://causal-learn.readthedocs.io/)
- [PyWhy Ecosystem](https://www.pywhy.org/)
- [Kaggle Dataset](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)

## ⏱️ Weekend Timeline

| When | Task | Hours |
|---|---|---|
| Saturday AM | Setup + download data | 1-2h |
| Saturday PM | Steps 1-3 (data + discovery + DAG) | 2-3h |
| Sunday AM | Steps 4-5 (ATE + refutation) | 2-3h |
| Sunday PM | Polish + experiment | 2-3h |

**Total: ~8-10 hours**

## 📜 License

MIT — use freely for learning and research.
