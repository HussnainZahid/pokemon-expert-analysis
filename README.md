# 🎮 Pokémon Expert Analysis

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://streamlit.io/)

> **Complete Production-Grade Data Analytics & Machine Learning Project**

A full expert-level analysis of the Pokémon dataset (801 Pokémon, Gen 1–7) using a **professional 10-phase data science pipeline**. This project includes deep Exploratory Data Analysis (EDA), advanced feature engineering, a high-accuracy Legendary predictor, and a beautiful interactive dashboard.



---

## ✨ Key Features

- **Expert 10-Phase Pipeline** – End-to-end workflow from scoping to deployment and monitoring.
- **Advanced Feature Engineering** – 10+ powerful engineered features (e.g., stat ratios, `Avg_Weakness`, `Type_Combo`, `High_Power`).
- **Legendary Status Predictor** – Random Forest classification model achieving **ROC-AUC > 0.98**, backed by SHAP explainability.
- **Interactive Streamlit Dashboard** – Live filtering, stats explorer, and real-time predictions.
- **Modular & Reproducible Code** – Clean, object-oriented `src/` package (`data_utils.py`, `modeling_utils.py`).
- **Production-Ready Structure** – Structured using industry best practices, perfect for portfolios and job interviews.

## 📊 Key Insights

- **Stat Disparities**: Legendary Pokémon have dramatically higher `base_total` (median ~600) compared to non-legendaries (median ~400).
- **Type Dominance**: Dragon, Steel, and Psychic types dominate the highest stat brackets.
- **Predictive Power**: `Avg_Weakness`, `base_total`, and specific stat ratios are the strongest predictors of Legendary status.
- **Typing Balance**: Dual-type Pokémon generally exhibit more balanced and versatile stat profiles.

## 🛠️ Tech Stack

- **Data Processing**: `pandas`, `numpy`
- **Data Visualization**: `Plotly`, `Seaborn`, `Matplotlib`
- **Machine Learning**: `scikit-learn` (Random Forest), `SHAP` (Model Explainability)
- **Web Dashboard**: `Streamlit`
- **Environment**: Python 3.10+

---

## 📁 Project Structure

```text
pokemon-expert-analysis/
├── data/
│   ├── raw/                  ← pokemon.csv (original dataset)
│   └── processed/            ← cleaned & engineered files
├── notebooks/
│   └── 01_pokemon_full_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── data_utils.py
│   └── modeling_utils.py
├── dashboard/
│   └── streamlit_app.py
├── reports/
│   └── figures/              ← all plots & SHAP output images
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🚀 Getting Started

Follow these steps to run the analysis and dashboard locally.

### 1. Clone the Repository
```bash
git clone https://github.com/HussnainZahid/pokemon-expert-analysis.git
cd pokemon-expert-analysis
```

### 2. Create a Virtual Environment
```bash
python -m venv venv

# Activate on Windows:
venv\Scripts\activate      
# Activate on Mac/Linux:
source venv/bin/activate  
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Full Analysis
Launch the Jupyter Notebook to explore the data and train the models:
```bash
jupyter notebook notebooks/01_pokemon_full_analysis.ipynb
```
> *Note: Run all cells in the notebook to generate the `data/processed/pokemon_engineered.csv` file required for the dashboard.*

### 5. Launch the Interactive Dashboard
```bash
streamlit run dashboard/streamlit_app.py
```

---

## 📈 Results

* **Legendary Prediction Model**: Achieved an **ROC-AUC score of ≈ 0.98+**.
* **Top Predictive Features** *(Derived from SHAP values)*: 
  1. `base_total`
  2. `Avg_Weakness`
  3. `High_Power`
  4. `Atk_Def_Ratio`

---

## 📸 Screenshots

*(Add screenshots of your interactive dashboard, EDA charts, and SHAP summary plots here to showcase your work visually.)*

---

## 👨‍💻 Author

**Hussnain Zahid**  
*Built as a complete expert portfolio project to demonstrate end-to-end data science capabilities.*

## 📄 License

This project is licensed under the **MIT License** – Feel free to use, modify, and learn from this project!
