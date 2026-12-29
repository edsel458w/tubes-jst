# Klasifikasi dengan Multilayer Perceptron: Customer Churn dan Fetal Health

Tugas Besar Jaringan Syaraf Tiruan. Proyek ini berisi dua model Multilayer Perceptron (MLP) pada dua dataset berbeda.

| | Model 1: Customer Churn | Model 2: Fetal Health |
|---|---|---|
| Folder | [`Tahapan model 1/`](Tahapan%20model%201) | [`Tahapan model 2/`](Tahapan%20model%202) |
| Tugas | Memprediksi pelanggan yang berhenti berlangganan (2 kelas) | Mengklasifikasikan kondisi janin dari data kardiotokografi (3 kelas) |
| Arsitektur | 45–64–32–1, ReLU, sigmoid | 21–128–64–32–3, Tanh, softmax |
| Optimizer | Adam | AdamW |
| Hasil test model terpilih | F1 0,624; ROC-AUC 0,841 | Macro F1 0,796; accuracy 0,899 |

Angka kedua model tidak bisa dibandingkan langsung karena dataset, jumlah kelas, dan metriknya berbeda.

## Model 1: Customer Churn

Memprediksi pelanggan telekomunikasi yang akan berhenti berlangganan (churn) pada dataset Telco Customer Churn. Penjelasan arsitektur yang lebih rinci ada di [README_ARSITEKTUR.md](Tahapan%20model%201/README_ARSITEKTUR.md).

### Hasil

Evaluasi pada 1.057 data test dengan threshold 0,5. Model terpilih (E11) dipilih dari 15 konfigurasi berdasarkan F1 validation, sebelum data test dibuka.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy (selalu "tidak churn") | 0,734 | 0,000 | 0,000 | 0,000 | 0,500 |
| E01: MLP baseline | **0,804** | **0,695** | 0,470 | 0,561 | **0,846** |
| E11: MLP + class weight (terpilih) | 0,759 | 0,533 | **0,754** | **0,624** | 0,841 |

E11 mendeteksi 212 dari 281 pelanggan churn, sedangkan baseline mendeteksi 132. Sebagai gantinya, pelanggan bertahan yang salah diprediksi churn naik dari 58 menjadi 186. ROC-AUC kedua model hampir sama, jadi class weight terutama menggeser keseimbangan recall dan precision, bukan memperbaiki kemampuan model membedakan kedua kelas.

Selisih F1 E11 terhadap baseline adalah +6,4 poin persentase (interval paired bootstrap 95%: 1,5 sampai 11,5).

![Confusion matrix pada data test](Tahapan%20model%201/Dataset%20CSV/mlp_evaluation/run_20261225_182932_757918/test_confusion_matrices.png)

### Metode

- **Data:** 7.043 pelanggan, 21 kolom, sekitar 26,5% churn.
- **Preprocessing:** 11 nilai `TotalCharges` kosong pada pelanggan dengan tenure 0 diisi 0. Fitur numerik distandardisasi dan fitur kategorikal di-one-hot encode, menghasilkan 45 fitur. Preprocessor di-fit hanya pada data training.
- **Split:** stratified 70/15/15 (4.930 training, 1.056 validation, 1.057 test), seed 42.
- **Arsitektur:** 45–64–32–1, ReLU pada hidden layer, sigmoid pada output, 5.057 parameter.
- **Training:** Adam (learning rate 0,001), binary crossentropy, batch size 32, maksimum 100 epoch, early stopping dengan patience 10.
- **Tuning:** E02–E15 masing-masing mengubah satu faktor dari baseline: aktivasi, optimizer, loss, regularisasi, class weight, jumlah neuron, learning rate, atau batch size.

### Struktur

| Lokasi | Isi |
|---|---|
| `Tahapan model 1/EDA_Telco_Customer_Churn.ipynb` | Eksplorasi data |
| `Tahapan model 1/02_Data_Preprocessing.ipynb` | Cleaning, split, encoding, scaling |
| `Tahapan model 1/03_MLP_Baseline.ipynb` | Training MLP baseline |
| `Tahapan model 1/04_Hyperparameter_Tuning.ipynb` | 15 eksperimen dan pemilihan model |
| `Tahapan model 1/05_Model_Evaluation.ipynb` | Evaluasi akhir pada data test |
| `Tahapan model 1/Dataset CSV/` | Dataset mentah serta artefak tiap tahap |

Model terpilih: `Tahapan model 1/Dataset CSV/mlp_tuning/run_20261225_180406_289672/best_mlp.keras`

## Model 2: Fetal Health

Mengklasifikasikan data kardiotokografi (CTG) menjadi Normal, Suspect, atau Pathological pada dataset [Fetal Health Classification](https://www.kaggle.com/datasets/andrewmvd/fetal-health-classification). Model ini dibuat untuk pembelajaran, bukan alat diagnosis klinis.

### Hasil

Evaluasi pada 317 data test. Model terpilih (trial_08) dipilih dari 16 konfigurasi berdasarkan macro F1 validation, sebelum data test dibuka.

| Model | Accuracy | Balanced accuracy | Macro F1 | Recall Normal | Recall Suspect | Recall Pathological |
|---|---:|---:|---:|---:|---:|---:|
| MLP baseline | **0,909** | 0,756 | **0,801** | **0,992** | 0,545 | **0,731** |
| trial_08: MLP + class weight (terpilih) | 0,899 | **0,791** | 0,796 | 0,947 | **0,773** | 0,654 |

**Tuning tidak terbukti menaikkan macro F1 pada data test.** Selisih model terpilih terhadap baseline adalah −0,5 poin persentase (interval paired bootstrap 95%: −6,6 sampai 5,3), walaupun pada validation macro F1 naik dari 0,900 menjadi 0,915.

Yang berubah adalah jenis kesalahannya. Model terpilih mengenali 34 dari 44 kasus Suspect, sedangkan baseline 24. Sebagai gantinya, kasus Pathological yang dikenali turun dari 19 menjadi 17 dari 26, dan kasus Normal yang salah diklasifikasikan naik dari 2 menjadi 13.

![Confusion matrix Fetal Health pada data test](Tahapan%20model%202/fetal_health_evaluation/test_confusion_matrices.png)

### Metode

- **Data:** 2.126 observasi, 21 fitur numerik, tidak seimbang (sekitar 78% Normal, 14% Suspect, 8% Pathological).
- **Preprocessing:** 13 duplikat penuh dan 4 baris dengan fitur identik tetapi label berbeda dikeluarkan, menyisakan 2.109 baris. Semua fitur distandardisasi dengan scaler yang di-fit hanya pada data training.
- **Split:** stratified 70/15/15 (1.476 training, 316 validation, 317 test), seed 42.
- **Arsitektur:** 21–128–64–32–3, Tanh pada hidden layer, softmax pada output, 13.251 parameter.
- **Training baseline:** AdamW (learning rate 0,001, weight decay 0,0001), sparse categorical crossentropy, batch size 32, maksimum 100 epoch, early stopping dengan patience 15.
- **Tuning:** grid 16 kombinasi dari learning rate (0,001; 0,0005), weight decay (0,0001; 0,001), batch size (32; 64), dan class weight (tanpa; seimbang).
- **Konfigurasi terpilih:** learning rate 0,001, weight decay 0,001, batch size 64, class weight seimbang. Bobot terbaik diambil dari epoch 70.

### Struktur

| Lokasi | Isi |
|---|---|
| `Tahapan model 2/01_EDA.ipynb` | Eksplorasi data |
| `Tahapan model 2/02_Data_Preprocessing_Fetal_Health.ipynb` | Cleaning, split, scaling |
| `Tahapan model 2/03_MLP_Baseline_Fetal_Health.ipynb` | Training MLP baseline |
| `Tahapan model 2/04_Hyperparameter_Tuning_Fetal_Health.ipynb` | 16 eksperimen dan pemilihan model |
| `Tahapan model 2/05_Model_Evaluation_Fetal_Health.ipynb` | Evaluasi akhir pada data test |
| `Tahapan model 2/Database CSV anggota 2/` | Dataset mentah |
| `Tahapan model 2/fetal_health_*/` | Artefak tiap tahap |

Model terpilih: `Tahapan model 2/fetal_health_tuning/best_model.keras`

## Menjalankan

Notebook dijalankan dengan Python 3.10.11, TensorFlow 2.21.0, scikit-learn 1.7.2, pandas 2.3.3, dan NumPy 2.2.6. GPU tidak diperlukan.

```bash
python -m pip install notebook tensorflow==2.21.0 scikit-learn==1.7.2 pandas==2.3.3 numpy==2.2.6 joblib==1.5.3 matplotlib seaborn
jupyter notebook
```

Jalankan notebook dari folder modelnya masing-masing (`Tahapan model 1` atau `Tahapan model 2`) karena notebook memakai path relatif, lalu jalankan EDA, 02, 03, 04, dan 05 secara berurutan. Artefak setiap tahap sudah tersedia, jadi notebook 05 juga bisa langsung dijalankan.

Pada model 1, notebook 05 mengharapkan E11 sebagai pemenang tuning. Jika tuning ulang menghasilkan pemenang lain, sesuaikan notebook tersebut.

## Keterbatasan

- Setiap konfigurasi dilatih dengan satu seed, sehingga variasi antar-training belum terukur.
- Kedua model belum diuji pada data di luar dataset masing-masing.
- Data test Fetal Health hanya berisi 44 kasus Suspect dan 26 Pathological, sehingga recall kedua kelas ini mudah berubah oleh beberapa prediksi saja.
- Pada Fetal Health, baris dengan label bertentangan dikeluarkan, sehingga hasil evaluasi tidak mencakup kasus ambigu tersebut.
