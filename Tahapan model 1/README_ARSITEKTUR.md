# Arsitektur MLP untuk prediksi churn pelanggan Telco

Model **E04** menggunakan 45 fitur pelanggan untuk memperkirakan peluang pelanggan tetap berlangganan atau berhenti (*churn*). Model ini memperoleh F1 validasi tertinggi dari delapan eksperimen, yaitu **0,5887**. Pada data uji, E01 memperoleh F1 lebih tinggi.

## Alur prediksi

```mermaid
flowchart TD
    A["Input · 45 fitur"] --> B["Dense · 64 neuron · ReLU"]
    B --> C["Dropout · 20%"]
    C --> D["Dense · 32 neuron · ReLU"]
    D --> E["Dropout · 20%"]
    E --> F["Dense · 2 neuron · Softmax"]
    F --> G["Peluang tetap berlangganan"]
    F --> H["Peluang churn"]
```

Setiap neuron pada lapisan Dense menggabungkan masukan menggunakan bobot dan bias. Pada kedua lapisan tersembunyi, ReLU mengubah nilai negatif menjadi nol. Selama pelatihan, dropout secara acak menonaktifkan setiap aktivasi dengan peluang 20% untuk mengurangi risiko *overfitting*. Saat prediksi, dropout dinonaktifkan.

Softmax menghasilkan dua probabilitas yang jumlahnya satu. Model menggunakan ambang 0,5 pada probabilitas churn untuk menentukan kelas prediksi.

## Jumlah parameter

| Lapisan | Perhitungan | Parameter |
|---|---:|---:|
| Input | 45 fitur | 0 |
| Dense 1 | (45 + 1) × 64 | 2.944 |
| Dropout 1 | — | 0 |
| Dense 2 | (64 + 1) × 32 | 2.080 |
| Dropout 2 | — | 0 |
| Keluaran | (32 + 1) × 2 | 66 |
| **Total** | | **5.090** |

Angka 1 dalam setiap tanda kurung mewakili satu bias per neuron keluaran. Seluruh 5.090 parameter dapat dilatih.

## Pemilihan model

Kedelapan eksperimen menggunakan arsitektur **45–64–32–2**. Tabel berikut membandingkan F1 validasi untuk setiap kombinasi optimizer, fungsi loss, dan tingkat dropout. BCE berarti *binary cross-entropy* dan SCCE berarti *sparse categorical cross-entropy*.

| Optimizer | Loss | Tanpa dropout | Dropout 20% |
|---|---|---:|---:|
| Adam | BCE | E01 · 0,5799 | E02 · 0,5871 |
| Adam | SCCE | E03 · 0,5828 | **E04 · 0,5887** |
| RMSprop | BCE | E05 · 0,5759 | E06 · 0,5828 |
| RMSprop | SCCE | E07 · 0,5835 | E08 · 0,5574 |

E04 menggunakan Adam dengan laju pembelajaran 0,001 dan ukuran batch 32. Pelatihan berlangsung selama 16 epoch. Model yang disimpan berasal dari epoch ke-6.

Eksperimen hanya menggunakan satu seed (42). Selisih F1 validasi antara E04 dan E02 sebesar 0,0016 perlu diuji kembali dengan beberapa seed untuk menilai konsistensinya. Ukuran lapisan tersembunyi sama di semua eksperimen sehingga hasil ini belum menunjukkan apakah 64 dan 32 neuron merupakan pilihan optimal.

## Hasil pada data uji

Data uji terdiri dari 1.057 pelanggan, termasuk 281 pelanggan yang berhenti berlangganan.

| Model | Akurasi | Presisi | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| E01 (baseline) | 0,8042 | 0,6888 | 0,4804 | 0,5660 | 0,8434 |
| E04 (terpilih) | 0,7975 | 0,6893 | 0,4342 | 0,5328 | 0,8462 |

E04 mendeteksi 122 dari 281 pelanggan churn, sedangkan E01 mendeteksi 135. E04 menghasilkan 55 positif palsu dibandingkan 61 pada E01. Jika prioritasnya menjangkau sebanyak mungkin pelanggan yang akan berhenti, E01 memiliki recall lebih tinggi pada data uji ini.

Lihat [notebook delapan eksperimen](Telco_MLP_Colab_8_Eksperimen_Drive%20%281%29.ipynb) untuk menelusuri pelatihan dan evaluasi.
