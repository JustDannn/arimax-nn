# ARIMAX-NN: Eksogen Tren vs Dummy pada Data Wisman Bali Ngurah Rai

Repositori ini berisi pemodelan hybrid ARIMAX-Neural Network untuk jumlah kunjungan wisatawan mancanegara (wisman) bulanan melalui Bandara I Gusti Ngurah Rai, Bali, periode Januari 2008 sampai Desember 2019. Analisis membandingkan dua cara memasukkan variabel eksogen sesuai materi *Hybrid Models*, lalu menguji apakah komponen neural network pada residual ARIMAX meningkatkan akurasi ramalan.

## Isi repositori

| Path | Keterangan |
|---|---|
| `ARIMAX_NN_Tren_vs_Dummy_WismanBali.ipynb` | Notebook utama, sudah dijalankan lengkap dengan output |
| `data/wisman_bali_ngurah_rai_2008_2019.csv` | Data bulanan wisman Ngurah Rai, 144 observasi (sumber BPS) |
| `output/` | Gambar (fig01-fig05), ramalan testing 2019, akurasi model, ramalan 2020, dan ringkasan parameter model |
| `requirements.txt` | Paket Python yang dibutuhkan |

## Metode

Data training adalah Januari 2008 sampai Desember 2018 (132 observasi) dan data testing adalah Januari sampai Desember 2019 (12 observasi). Pemodelan dilakukan pada skala ln karena selang kepercayaan lambda Box-Cox memuat nol.

Variabel dummy disusun untuk dua jenis efek. Dummy variasi kalender mencakup Tahun Baru Imlek dan Idul Fitri, masing-masing untuk bulan hari raya ($D_{j,t}$) dan bulan sesudahnya ($D_{j,t-1}$). Dummy intervensi (pulse) mencakup gangguan abu vulkanik Agustus dan November 2015 serta erupsi Gunung Agung November 2017 sampai Januari 2018.

Skenario tren (deterministik) memasukkan tren waktu $t$ dan dummy bulan $M_1,\dots,M_{12}$ sebagai variabel eksogen bersama dummy kalender dan intervensi, dengan error ARMA tanpa differencing. Skenario dummy (stokastik) hanya memakai dummy kalender dan intervensi sebagai variabel eksogen, sedangkan tren dan musiman ditangani oleh differencing lag 1 dan lag 12.

Kedua skenario mengikuti lima langkah ARIMAX pada materi: penentuan dummy, penghilangan efek dummy untuk memperoleh $N_t$, identifikasi ARIMA untuk $N_t$, estimasi simultan, serta uji signifikansi dan diagnostik residual (Ljung-Box dan Anderson-Darling). Komponen NN berupa multilayer perceptron satu hidden layer dengan aktivasi logistik, input berupa lag residual ARIMAX dari operator AR model linear, dan jumlah neuron 1 sampai 15 yang dipilih berdasarkan RMSE validasi pada 12 bulan terakhir data training. Ramalan hybrid adalah jumlah ramalan ARIMAX dan ramalan NN pada skala ln.

## Hasil

| Model | Struktur | RMSE testing | MAPE testing |
|---|---|---|---|
| ARIMAX tren | $t$ + $M_1..M_{12}$ + dummy, error ARMA(1,2) | 20.924 | 3,80% |
| ARIMAX-NN tren | ARIMAX tren + NN (lag 1, 12, 13; 1 neuron) | 20.876 | 3,71% |
| ARIMAX dummy | dummy, error ARIMA(2,1,0)(0,1,1)12 | 22.939 | 3,97% |
| ARIMAX-NN dummy | ARIMAX dummy + NN (lag 1-3, 12-15; 3 neuron) | 26.576 | 4,74% |

ARIMAX-NN tren memiliki akurasi testing terbaik, tetapi perbaikannya terhadap ARIMAX tren sangat kecil karena residual ARIMAX sudah *white noise* dan normal. Pada skenario dummy, NN menurunkan error training tetapi menaikkan error testing, yang menandakan overfitting. Skenario tren meramal terlalu tinggi pada 11 dari 12 bulan 2019 karena koefisien tren mewakili pertumbuhan sekitar 11,2% per tahun, sedangkan kunjungan 2019 hanya naik 3,5% dari 2018. Bulan Imlek menaikkan kunjungan sekitar 8% di kedua skenario, sedangkan Idul Fitri tidak berpengaruh signifikan.

Ramalan Januari-Desember 2020 pada notebook menggambarkan kelanjutan pola 2008-2019 tanpa pandemi COVID-19.

## Menjalankan notebook

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook ARIMAX_NN_Tren_vs_Dummy_WismanBali.ipynb
```

Seluruh proses berjalan sekitar 1,5 menit. Hasil NN bersifat deterministik karena setiap jaringan memakai `random_state` tetap (0 sampai 9).
