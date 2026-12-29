# Arsitektur JST: Multilayer Perceptron 45–64–32–1

Model ini memprediksi apakah pelanggan telekomunikasi akan berhenti berlangganan (churn) pada dataset Telco Customer Churn. Jenis jaringannya Multilayer Perceptron (MLP): setiap neuron terhubung ke semua neuron di layer berikutnya, dan data mengalir satu arah dari input ke output.

Konfigurasi yang dipakai adalah E11, yaitu yang memiliki F1 validation tertinggi dari 15 eksperimen satu faktor di `04_Hyperparameter_Tuning.ipynb`.

## Gambar arsitektur

![Arsitektur MLP 45-64-32-1](Dataset%20CSV/mlp_baseline/architecture_neurons.png)

Titik tiga berarti tidak semua neuron digambar. Jumlah neuron sebenarnya tertulis di bawah setiap layer.

## Penjelasan setiap layer

| Layer | Neuron | Aktivasi | Perhitungan parameter | Parameter |
|---|---:|---|---|---:|
| Input | 45 | – | – | 0 |
| Hidden 1 | 64 | ReLU | (45 + 1) × 64 | 2.944 |
| Hidden 2 | 32 | ReLU | (64 + 1) × 32 | 2.080 |
| Output | 1 | Sigmoid | (32 + 1) × 1 | 33 |
| **Total** | | | | **5.057** |

Angka +1 adalah bias. Semua parameter dilatih.

**Input (45 fitur).** Dataset memiliki 19 kolom fitur setelah `customerID` dan target `Churn` dipisahkan. Preprocessing mengubahnya menjadi 45 fitur:
- 3 fitur numerik yang distandardisasi: `tenure`, `MonthlyCharges`, `TotalCharges`
- 1 fitur biner: `SeniorCitizen`
- 41 fitur hasil one-hot encoding dari 15 kolom kategorikal

**Hidden 1 (64 neuron, ReLU).** Menggabungkan ke-45 fitur menjadi 64 representasi baru, sehingga interaksi antar fitur dapat dipelajari.

**Hidden 2 (32 neuron, ReLU).** Merangkum keluaran hidden 1 menjadi 32 representasi yang lebih ringkas sebelum keputusan akhir.

**Output (1 neuron, Sigmoid).** Menghasilkan skor antara 0 dan 1. Pelanggan diprediksi churn jika skornya lebih dari 0,5.

## Cara kerja

Pada forward pass, setiap layer menghitung jumlah berbobot lalu menerapkan fungsi aktivasi:

```text
h1 = ReLU(W1 · x  + b1)
h2 = ReLU(W2 · h1 + b2)
ŷ  = Sigmoid(W3 · h2 + b3)

ReLU(z)    = max(0, z)
Sigmoid(z) = 1 / (1 + e^(-z))
```

Prediksi ŷ dibandingkan dengan label asli memakai loss function. Backpropagation menghitung gradien loss terhadap setiap bobot, lalu optimizer memperbarui bobot tersebut. Proses ini berulang untuk setiap batch dan epoch.

## Konfigurasi training

| Komponen | Nilai | Alasan |
|---|---|---|
| Loss | Binary crossentropy | Sesuai untuk klasifikasi dua kelas dengan output sigmoid |
| Optimizer | Adam, learning rate 0,001 | Menyesuaikan besar langkah untuk setiap bobot |
| Class weight | Bertahan 0,681; churn 1,885 | Churn hanya sekitar 26,5% data, sehingga kesalahannya diberi bobot lebih besar |
| Batch size | 32 | Bobot diperbarui setiap 32 data |
| Epoch | Maksimum 100 | Dibatasi oleh early stopping |
| Early stopping | `val_loss`, patience 10 | Berhenti saat tidak membaik dan mengembalikan bobot terbaik untuk menekan overfitting |
| Dropout dan L2 | Tidak dipakai | Keduanya tidak menaikkan F1 validation dalam eksperimen (E09 dan E10) |
| Seed | 42 | Agar hasil lebih mudah direproduksi |

Training berhenti setelah 18 epoch, dan bobot terbaik diambil dari epoch 8. Waktu training sekitar 17,7 detik.

## Kinerja pada data test

Pengujian memakai 1.057 pelanggan yang tidak dipakai untuk training.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline tanpa class weight (E01) | 0,804 | 0,695 | 0,470 | 0,561 | 0,846 |
| **Dengan class weight (E11)** | 0,759 | 0,533 | **0,754** | **0,624** | 0,841 |

E11 menemukan 212 dari 281 pelanggan churn, sedangkan baseline menemukan 132. Konsekuensinya, pelanggan bertahan yang salah diprediksi churn naik dari 58 menjadi 186.

## Percobaan untuk melihat pengaruh parameter

Model yang digunakan tetap satu, yaitu E11. Percobaan lain dipakai untuk mengetahui apa yang memengaruhi kinerjanya. E02–E15 masing-masing mengubah satu hal dari baseline E01, sedangkan pengaturan lainnya tetap sama. Semua angka berasal dari data validation (1.056 pelanggan).

| ID | Yang diubah | Accuracy | Precision | Recall | F1 | ROC-AUC | Parameter | Waktu training (detik) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E01 | Baseline (64–32, ReLU, Adam, BCE) | 0,803 | 0,659 | 0,532 | 0,589 | 0,844 | 5.057 | 14,0 |
| E02 | Aktivasi: Tanh | 0,810 | 0,701 | 0,493 | 0,579 | 0,847 | 5.057 | 17,8 |
| E03 | Aktivasi: Leaky ReLU | 0,796 | 0,646 | 0,514 | 0,573 | 0,845 | 5.057 | 14,9 |
| E04 | Aktivasi: GELU | 0,802 | 0,670 | 0,500 | 0,573 | 0,845 | 5.057 | 13,8 |
| E05 | Optimizer: AdamW | 0,803 | 0,659 | 0,532 | 0,589 | 0,844 | 5.057 | 13,9 |
| E06 | Optimizer: RMSprop | 0,803 | 0,645 | 0,571 | 0,606 | 0,842 | 5.057 | 14,2 |
| E07 | Optimizer: SGD | 0,802 | 0,639 | 0,582 | 0,609 | 0,843 | 5.057 | 79,8 |
| E08 | Loss: binary focal crossentropy | 0,804 | 0,665 | 0,525 | 0,587 | 0,840 | 5.057 | 13,8 |
| E09 | Regularisasi: dropout 0,2 | 0,802 | 0,658 | 0,529 | 0,586 | 0,844 | 5.057 | 17,7 |
| E10 | Regularisasi: L2 0,001 | 0,806 | 0,698 | 0,471 | 0,563 | 0,844 | 5.057 | 34,1 |
| **E11** | Class weight seimbang (**terpilih**) | 0,749 | 0,517 | 0,796 | **0,627** | 0,843 | 5.057 | 17,7 |
| E12 | Hidden layer: 32–16 | 0,799 | 0,636 | 0,568 | 0,600 | 0,847 | 2.017 | 17,3 |
| E13 | Hidden layer: 128–64 | 0,806 | 0,690 | 0,486 | 0,570 | 0,845 | 14.209 | 15,0 |
| E14 | Learning rate: 0,0001 | 0,798 | 0,625 | 0,600 | 0,612 | 0,845 | 5.057 | 34,9 |
| E15 | Batch size: 64 | 0,802 | 0,643 | 0,571 | 0,605 | 0,844 | 5.057 | 11,6 |

- **Class weight** paling berpengaruh: F1 naik dari 0,589 menjadi 0,627 dan recall dari 0,532 menjadi 0,796, tetapi precision dan accuracy turun.
- **Aktivasi** Tanh, Leaky ReLU, dan GELU menghasilkan F1 sedikit di bawah ReLU.
- **Optimizer** RMSprop dan SGD menghasilkan F1 sedikit di atas Adam, sedangkan AdamW sama. SGD memerlukan waktu training paling lama karena berjalan sampai batas 100 epoch.
- **Loss** focal menghasilkan F1 yang hampir sama dengan binary crossentropy.
- **ROC-AUC** semua percobaan berdekatan (0,840–0,847), sehingga kemampuan membedakan kedua kelas hampir sama. Perbedaan F1 terutama berasal dari keseimbangan precision dan recall pada threshold 0,5.

## Pengaruh ukuran arsitektur

Tiga ukuran hidden layer dibandingkan pada data validation, semuanya tanpa class weight:

| Hidden layer | Parameter | F1 | ROC-AUC | Waktu training | Epoch |
|---|---:|---:|---:|---:|---:|
| 32–16 (E12) | 2.017 | 0,600 | 0,847 | 17,3 detik | 17 |
| 64–32 (E01) | 5.057 | 0,589 | 0,844 | 14,0 detik | 12 |
| 128–64 (E13) | 14.209 | 0,570 | 0,845 | 15,0 detik | 14 |

- Menambah parameter tidak menaikkan F1 pada percobaan ini.
- Waktu training tidak naik sebanding dengan jumlah parameter, karena early stopping membuat jumlah epoch tiap model berbeda.
- Kenaikan F1 terbesar dari 15 eksperimen berasal dari class weight (0,589 menjadi 0,627), bukan dari ukuran jaringan.

## Keterbatasan

- Setiap konfigurasi dilatih dengan satu seed, sehingga selisih kecil antar model bisa berasal dari variasi training.
- Class weight hanya diuji pada ukuran 64–32, jadi belum diketahui apakah ukuran lain akan lebih baik dengan class weight.
