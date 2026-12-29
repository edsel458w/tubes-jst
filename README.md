# Model 1 — Prediksi Customer Churn dengan MLP

Proyek Jaringan Syaraf Tiruan ini menggunakan Multilayer Perceptron (MLP) untuk memprediksi apakah pelanggan telekomunikasi akan berhenti berlangganan. Satu notebook Google Colab mencakup eksplorasi data, prapemrosesan, pelatihan, pemilihan model, dan evaluasi akhir.

## Menjalankan di Google Colab

1. Unduh [dataset Telco Customer Churn](Tahapan%20model%201/Dataset%20CSV/WA_Fn-UseC_-Telco-Customer-Churn.csv) dan simpan di Google Drive dalam folder `MyDrive/JST/Telco_MLP/Dataset CSV/`. Pertahankan nama file `WA_Fn-UseC_-Telco-Customer-Churn.csv`.
2. Unggah [notebook Telco MLP 8 Eksperimen](Tahapan%20model%201/Telco_MLP_Colab_8_Eksperimen_Drive%20%281%29.ipynb) ke Google Colab. Jika lokasi dataset berbeda, sesuaikan `PROJECT_DIR` atau `DATA_DIR` di sel kode pertama.
3. Pilih **Runtime → Run all** dan izinkan Colab mengakses Google Drive saat diminta.
4. Setelah sel terakhir selesai, buka `MyDrive/JST/Telco_MLP/Telco_MLP_Results.zip` untuk mengambil hasil eksperimen.

## Delapan eksperimen

Notebook menguji seluruh kombinasi dua optimizer (Adam dan RMSprop), dua fungsi loss (binary cross-entropy dan sparse categorical cross-entropy), serta dua tingkat dropout (0 dan 0,2). Model dipilih berdasarkan F1 pada data validasi sebelum evaluasi pada data uji.

**E04** memperoleh F1 validasi 0,5887, dibandingkan dengan 0,5799 untuk baseline E01. E04 menggunakan Adam, sparse categorical cross-entropy, dan dropout 0,2. Arsitekturnya terdiri dari 45 fitur masukan, dua lapisan tersembunyi berisi 64 dan 32 neuron, serta dua neuron keluaran, dengan total 5.090 parameter.

## Hasil pada data uji

Hasil berikut berasal dari keluaran yang tersimpan di notebook Colab. Data uji mencakup 1.057 pelanggan, termasuk 281 pelanggan yang berhenti berlangganan.

| Model | Akurasi | Presisi | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| E01 (baseline) | 0,8042 | 0,6888 | 0,4804 | 0,5660 | 0,8434 |
| E04 (terpilih) | 0,7975 | 0,6893 | 0,4342 | 0,5328 | 0,8462 |

Pada data uji, F1 E04 lebih rendah 3,33 poin persentase dibandingkan E01. E04 menghasilkan 6 kesalahan positif lebih sedikit, tetapi melewatkan 13 pelanggan churn lebih banyak. E04 tetap tercatat sebagai model terpilih karena keputusan dibuat berdasarkan data validasi.

Dokumentasi arsitektur terpisah dan artefak pelatihan lama di folder `Dataset CSV` berasal dari eksperimen sebelumnya. Gunakan notebook Colab dan ZIP yang dihasilkannya sebagai acuan untuk delapan eksperimen ini.
