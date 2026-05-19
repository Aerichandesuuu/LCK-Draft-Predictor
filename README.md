
# LCK Draft Predictor & Analyzer

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Optimized-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red.svg)

## 📌 Overview
An end-to-end Machine Learning pipeline that predicts the outcome of League of Legends Champions Korea (LCK) professional matches. Instead of solely relying on individual champion win rates, this model captures the **Meta LCK** by analyzing Head-to-Head team matchups and full team compositions (Draft Phase). 

## ✨ Key Features
- **Data Engineering**: Processed and cleaned raw esports timeline data from Oracle's Elixir.
- **Advanced Feature Engineering**: Transformed standard 10-row player data into a consolidated **Head-to-Head Matrix**, capturing the synergy and counter-picks between the Blue and Red sides.
- **High-Performance Modeling**: Upgraded from a baseline Random Forest (52% accuracy) to an **XGBoost Classifier** trained via GPU (`device='cuda'`), achieving a solid **~60% accuracy** (a significant edge in sports betting/predictions).
- **Interactive UI**: Deployed a lightweight web application using Streamlit. CPU-fallback (`device='cpu'`) was implemented during inference to optimize RAM usage and prevent server crashes.

## 🛠️ Tech Stack
- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-Learn (Random Forest), XGBoost
- **Deployment & UI**: Streamlit
- **Tools**: Jupyter Notebook, VS Code

## 📂 Project Structure
```text
LCK_Draft_Predictor/
│
├── data/
│   ├── raw/                  # Raw CSV files from Oracle's Elixir
│   └── processed/            # Cleaned and encoded datasets
├── notebooks/                
│   ├── 01_data_exploration.ipynb  # EDA & Feature Engineering
│   └── 02_model_training.ipynb    # Model tuning and GPU training
├── src/                      
│   ├── lck_xgb_model.pkl     # Trained XGBoost model
│   ├── champ_dict.pkl        # Champion label encoders
│   └── team_dict.pkl         # Team label encoders
├── app.py                    # Streamlit web application
├── requirements.txt          # Dependencies
└── README.md