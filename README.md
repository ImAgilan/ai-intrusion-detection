# AI-Based Real-Time Network Intrusion Detection System

**COM763 Advanced Machine Learning — Portfolio Task 1**  
Wrexham University

## Project Overview
Machine learning system for real-time network intrusion detection using the CICIoT2023 dataset. Classifies network traffic as Benign or one of 33 attack types.

## Dataset
CICIoT2023 — Canadian Institute for Cybersecurity  
306,514 records | 34 classes | 33 features

## Models Trained
| Model | Accuracy | F1 Score | Recall |
|---|---|---|---|
| Random Forest ✅ | 94.83% | 97.24% | 94.86% |
| Decision Tree | ~94% | ~95% | ~95% |
| XGBoost | ~95% | ~97% | ~95% |
| SVM | ~93% | ~96% | ~94% |

## Selected Model
**Random Forest** — highest F1 Score (97.24%) and strong Recall (94.86%)

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Live Demo
[Streamlit App Link — add after deployment]

## Repository Structure
- `app.py` — Streamlit web application
- `Notebook_Step1_Dataset_Analysis.ipynb` — Dataset exploration
- `Notebook_Steps2to6.ipynb` — Preprocessing, EDA, Training, Evaluation
- `model.pkl` — Trained Random Forest model
- `requirements.txt` — Python dependencies