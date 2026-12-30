# Mental Health Risk Screening

A simple web app using machine learning and deep learning to screen mental health risk from tabular behavioral data.

## 1. Streamlit Link
- **Live Demo:** https://YOUR-APP-NAME.streamlit.app *(replace with your Streamlit Community Cloud link)*

## 2. Topic Selection
- **Topic:** Mental Health Risk Screening
- **Data Type:** Tabular data with over 20,000 rows and 12+ columns.

## 3. Dataset Collection
- **File:** `Mental Health Dataset.csv` (~292,000 rows, 29.6 MB)
- **Target:** Binary classification (`No` / `Yes`)
- **Test Set Size:** 18,818 rows (`9,859` No, `8,959` Yes)

## 4. Deep Learning & ML Models Used
This project uses two models trained on the same dataset:
- **FNN (Feedforward Neural Network):** Deep learning model built with TensorFlow/Keras (`fnn.py` → `fnn_model.keras`).
- **XGBoost Classifier:** Gradient-boosted decision tree model (`model_xgboost.py` → `xgboost_model.joblib`).

## 5. Results (FNN & XGBoost)

### XGBoost Classification Report
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **No** | 1.00 | 0.99 | 0.99 | 9,859 |
| **Yes** | 0.99 | 1.00 | 0.99 | 8,959 |
| **Accuracy** | | | **0.99** | **18,818** |
| **Macro Avg** | 0.99 | 0.99 | 0.99 | 18,818 |
| **Weighted Avg** | 0.99 | 0.99 | 0.99 | 18,818 |

### FNN Classification Report
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **No** | 1.00 | 0.99 | 0.99 | 9,859 |
| **Yes** | 0.99 | 1.00 | 0.99 | 8,959 |
| **Accuracy** | | | **0.99** | **18,818** |
| **Macro Avg** | 0.99 | 0.99 | 0.99 | 18,818 |
| **Weighted Avg** | 0.99 | 0.99 | 0.99 | 18,818 |

## 6. How Both Models Work & Their Differences

### XGBoost (Tree-Based Logic)
- **Logic:** It builds many small **decision trees** one after another (like a series of `if–else` questions about the data).
- **How it improves:** Each new tree focuses specifically on **fixing the mistakes** made by the previous trees, then combines all their answers into one final prediction.

### FNN / Feedforward Neural Network (Deep Learning Logic)
- **Logic:** It passes the input data forward through **layers of connected neurons**, where each connection has a weight (importance score).
- **How it improves:** After making a guess, it checks how wrong it was and adjusts those weights backward (**backpropagation**) over multiple rounds (*epochs*) until its predictions get accurate.

### What Makes Them Different?
| Feature | XGBoost | FNN |
| :--- | :--- | :--- |
| **Core Structure** | Sequence of decision trees (`if–else` rules) | Layers of artificial neurons (math weights) |
| **Learning Style** | Fixes errors step-by-step, tree by tree | Adjusts all weights gradually across epochs |
| **Best At** | Tabular data with clear category/number rules | Learning smooth, complex patterns across features |
| **In This Project** | 0.99 accuracy (fast, lightweight) | 0.99 accuracy (missed only 21 `Yes` cases out of 8,959) |

