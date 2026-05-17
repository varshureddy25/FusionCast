# 📦 FusionCast — AI-Powered Multi-Product Demand Forecasting

> An intelligent demand forecasting and inventory management system powered by LSTM neural networks. Built with Streamlit for an interactive, real-time dashboard experience.

---

## 🚀 Features

| Feature | Description |
|---------|-------------|
| **LSTM Forecasting** | Deep learning model (2-layer LSTM with Dropout) trained on historical sales data |
| **Multi-Product Support** | Analyze and forecast for any product in your dataset |
| **Risk Assessment** | Automatic inventory risk classification (HIGH / MEDIUM / LOW) |
| **Stock Depletion Estimate** | Predicts when stock will run out based on forecast |
| **Interactive Charts** | Plotly-powered visualizations with hover, zoom, and pan |
| **Day-by-Day Forecast** | Detailed table showing predicted sales for each future day |
| **Restock Recommendations** | Actionable inventory guidance with exact order quantities |
| **CSV Export** | Download forecast results for offline analysis |
| **Multi-Product Comparison** | Compare sales trends across all products |

---

## 🏗️ Architecture

```
FusionCast/
├── streamlit_app.py          # Main Streamlit dashboard
├── agents/                   # Modular AI agent scripts
│   ├── preprocessing_agent.py    # Data preprocessing & scaling
│   ├── training_agent.py         # LSTM model training
│   ├── evaluation_agent.py       # Model evaluation (MAE, RMSE, R², MAPE)
│   ├── forecasting_agent.py      # Multi-step future forecasting
│   ├── prediction_agent.py       # Single-step prediction
│   ├── visualization_agent.py    # Visualization & plotting
│   ├── sequence_agent.py         # Time-series sequence creation
│   ├── split_agent.py            # Train/test splitting
│   ├── data_agent.py             # Data loading
│   ├── eval_agent.py             # Quick evaluation
│   ├── train_agent.py            # Baseline training
│   └── inference_agent.py        # Model inference
├── models/                   # Saved trained models
├── data/                     # Processed datasets
├── .streamlit/
│   └── config.toml           # Custom dark theme
├── requirements.txt
└── README.md
```

---

## 🧠 How It Works

### 1. Data Input
Upload a CSV file with columns: `date`, `product`, `sales`, `current_stock`

### 2. Model Training
- A **2-layer LSTM neural network** (64 → 32 units) with Dropout regularization
- Trained with **EarlyStopping** to prevent overfitting
- Results are **cached** for fast subsequent interactions

### 3. Forecasting
- Generates predictions for 7, 14, or 30 days ahead
- Uses rolling window approach for multi-step forecasting

### 4. Business Intelligence
- **Risk Level**: Based on stock-to-demand ratio
  - `HIGH`: Stock < 50% of forecast demand
  - `MEDIUM`: Stock 50-100% of forecast demand
  - `LOW`: Stock ≥ 100% of forecast demand
- **Reorder Level**: Forecast demand + safety stock buffer
- **Stockout Estimate**: Days until inventory depletion

---

## 📊 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **RMSE** | Root Mean Squared Error — measures prediction accuracy |
| **MAE** | Mean Absolute Error — average prediction deviation |
| **R² Score** | Coefficient of determination — model fit quality (0 to 1) |
| **MAPE** | Mean Absolute Percentage Error — percentage-based accuracy |

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.8+
- pip

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run the App
```bash
streamlit run streamlit_app.py
```

The app will open at `http://localhost:8501`

---

## 📁 Dataset Format

Your CSV file should have the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `date` | Date (YYYY-MM-DD) | Sales date |
| `product` | String | Product identifier (A, B, C, etc.) |
| `sales` | Integer | Number of units sold |
| `current_stock` | Integer | Available inventory |

### Sample Data
```csv
date,product,sales,current_stock
2024-01-01,A,176,964
2024-01-02,A,187,927
2024-01-03,B,107,940
```

---

## 🛠️ Tech Stack

- **Python** — Core language
- **TensorFlow / Keras** — LSTM neural network
- **Streamlit** — Interactive web dashboard
- **Plotly** — Interactive data visualizations
- **Scikit-learn** — Preprocessing & evaluation metrics
- **Pandas / NumPy** — Data manipulation

---

## 📸 Screenshots

> Upload your dataset and explore forecasts for any product with interactive charts, risk alerts, and actionable recommendations.

---

## 👥 Team

College Project — 2024

---

## 📄 License

This project is developed for academic purposes.
