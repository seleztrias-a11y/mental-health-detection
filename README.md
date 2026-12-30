# Mental Health Risk Screening (Human-in-the-Loop)

Aplikasi web berbasis machine learning dan deep learning untuk membantu skrining awal risiko kesehatan mental berbasis data perilaku kategorikal. Sistem ini dirancang sebagai **human-in-the-loop**—membantu tenaga profesional menandai potensi risiko, **bukan** menggantikan diagnosis klinis.

## Live Demo

* **Streamlit App:** `https://NAMA-APP-KAMU.streamlit.app` *(ganti dengan link hasil deploy dari Streamlit Community Cloud)*

## Dataset

* **File:** `Mental Health Dataset.csv` (±292.000 baris, 29,6 MB)
* **Tipe Data:** Data tabular kategorikal (perilaku & riwayat kesehatan mental)
* **Preprocessing:** Deduplikasi data dan *stratified train/test split* untuk memastikan evaluasi yang adil.
* **Target:** Klasifikasi biner (`No` / `Yes`)

## Struktur File

```text
├── app.py                     # Aplikasi web Streamlit
├── model_xgboost.py           # Script training model XGBoost
├── fnn.py                     # Script training model Feedforward Neural Network (FNN)
├── Mental Health Dataset.csv  # Dataset utama
├── xgboost_model.joblib       # Model XGBoost tersimpan
├── fnn_model.keras            # Model FNN tersimpan
├── feature_columns.joblib     # Urutan kolom fitur untuk inferensi
├── requirements.txt           # Daftar dependensi Python
└── README.md
```

## Model & Hasil Evaluasi

Sistem menggabungkan dua model klasifikasi:

1. **XGBoost Classifier** (`model_xgboost.py`)
2. **Feedforward Neural Network / FNN** (`fnn.py`, TensorFlow/Keras)

| Model | Accuracy | Precision (Yes) | Recall (Yes) | F1-Score (Yes) | Confusion Matrix |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FNN (Keras)** | 99.49% | 0.99 | 0.99 | 0.99 | `[[9809, 50], [46, 8913]]` |
| **XGBoost** | *(isi dari terminal)* | *(isi)* | *(isi)* | *(isi)* | *(isi)* |

*(Data uji FNN: 18.818 baris — 9.859 `No`, 8.959 `Yes`; 18.722 benar, 96 salah; epoch 20/20 `val_accuracy: 0.9948`, `val_loss: 0.0188`.)*

## Cara Menjalankan Secara Lokal

Pastikan menggunakan **Python 3.12** (dibutuhkan untuk kompatibilitas TensorFlow):

1. **Clone repository**

   ```bash
   git clone https://github.com/seleztrias-a11y/mental-health-detection.git
   cd mental-health-detection
   ```

2. **Install dependensi**

   ```bash
   py -3.12 -m pip install -r requirements.txt
   ```

3. **(Opsional) Latih ulang model** File model sudah tersedia di repo. Jika ingin melatih ulang dari awal:

   ```bash
   py -3.12 model_xgboost.py
   py -3.12 fnn.py
   ```

4. **Jalankan aplikasi Streamlit**

   ```bash
   py -3.12 -m streamlit run app.py
   ```

## Catatan Penggunaan

* Hasil prediksi hanya bersifat pendukung skrining awal dan **tidak boleh** digunakan sebagai diagnosis medis mandiri.
* Dependensi penting: `numpy>=2.0.2,<2.6` dipin agar kompatibel dengan TensorFlow, pandas, dan SciPy.