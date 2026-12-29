# Model 1: Prediksi Customer Churn dengan Multilayer Perceptron (MLP)

Tugas Besar Jaringan Syaraf Tiruan

Model ini memprediksi apakah pelanggan telekomunikasi akan berhenti berlangganan (*churn*) berdasarkan dataset Telco Customer Churn. Lihat [folder proyek](Tahapan%20model%201/) dan [penjelasan arsitektur MLP](Tahapan%20model%201/README_ARSITEKTUR.md).

## Hasil

Evaluasi pada 1.057 data test dengan threshold 0,5. Model terpilih (E11) dipilih dari 15 konfigurasi berdasarkan F1 validation, sebelum data test dibuka.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy (selalu "tidak churn") | 0,734 | 0,000 | 0,000 | 0,000 | 0,500 |
| E01: MLP baseline | **0,804** | **0,695** | 0,470 | 0,561 | **0,846** |
| E11: MLP + class weight (terpilih) | 0,759 | 0,533 | **0,754** | **0,624** | 0,841 |

E11 mendeteksi 212 dari 281 pelanggan churn, sedangkan baseline mendeteksi 132. Sebagai gantinya, pelanggan bertahan yang salah diprediksi churn naik dari 58 menjadi 186. ROC-AUC kedua model hampir sama, jadi class weight terutama menggeser keseimbangan recall dan precision, bukan memperbaiki kemampuan model membedakan kedua kelas.

Selisih F1 E11 terhadap baseline adalah +6,4 poin persentase (interval paired bootstrap 95%: 1,5 sampai 11,5).

![Confusion matrix pada data test](Tahapan%20model%201/Dataset%20CSV/mlp_evaluation/run_20261225_182932_757918/test_confusion_matrices.png)

## Metode

- **Data:** 7.043 pelanggan, 21 kolom, sekitar 26,5% churn.
- **Preprocessing:** 11 nilai `TotalCharges` kosong pada pelanggan dengan tenure 0 diisi 0. Fitur numerik distandardisasi dan fitur kategorikal di-one-hot encode, menghasilkan 45 fitur. Preprocessor di-fit hanya pada data training.
- **Split:** stratified 70/15/15 (4.930 training, 1.056 validation, 1.057 test), seed 42.
- **Arsitektur:** 45–64–32–1, ReLU pada hidden layer, sigmoid pada output, 5.057 parameter.
- **Training:** Adam (learning rate 0,001), binary crossentropy, batch size 32, maksimum 100 epoch, early stopping dengan patience 10.
- **Tuning:** E02–E15 masing-masing mengubah satu faktor dari baseline: aktivasi, optimizer, loss, regularisasi, class weight, jumlah neuron, learning rate, atau batch size.

## Struktur

| Lokasi | Isi |
|---|---|
| `Tahapan model 1/EDA_Telco_Customer_Churn.ipynb` | Eksplorasi data |
| `Tahapan model 1/02_Data_Preprocessing.ipynb` | Cleaning, split, encoding, scaling |
| `Tahapan model 1/03_MLP_Baseline.ipynb` | Training MLP baseline |
| `Tahapan model 1/04_Hyperparameter_Tuning.ipynb` | 15 eksperimen dan pemilihan model |
| `Tahapan model 1/05_Model_Evaluation.ipynb` | Evaluasi akhir pada data test |
| `Tahapan model 1/Dataset CSV/` | Dataset mentah serta artefak tiap tahap |

Model terpilih: `Tahapan model 1/Dataset CSV/mlp_tuning/run_20261225_180406_289672/best_mlp.keras`

## Menjalankan

Notebook dijalankan dengan Python 3.10.11, TensorFlow 2.21.0, scikit-learn 1.7.2, pandas 2.3.3, dan NumPy 2.2.6. GPU tidak diperlukan.

```bash
python -m pip install notebook tensorflow==2.21.0 scikit-learn==1.7.2 pandas==2.3.3 numpy==2.2.6 joblib==1.5.3 matplotlib seaborn
jupyter notebook
```

Buka folder `Tahapan model 1` di Jupyter agar path relatif berfungsi. Jalankan notebook sesuai urutan pada tabel struktur, mulai dari EDA hingga evaluasi. Jika menggunakan artefak yang tersedia, Anda bisa langsung menjalankan notebook 05.

Notebook 05 menggunakan konfigurasi E11. Jika hasil tuning ulang memilih konfigurasi lain, sesuaikan notebook evaluasi dengan hasil tersebut.

## Keterbatasan

- Setiap konfigurasi dilatih dengan satu seed sehingga variasi hasil antarproses pelatihan belum terukur.
- Model belum diuji pada data di luar dataset Telco Customer Churn.
