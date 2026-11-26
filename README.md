# Simulasi prediksi penyakit jantung

Aplikasi Streamlit yang memperlihatkan langkah demi langkah cara model Decision Tree dan Random Forest mengubah 13 parameter pasien menjadi keputusan akhir.

## Struktur repositori

- `app.py`: halaman utama Streamlit untuk masukan pasien, keputusan, diagram pohon, dan tabel jalur.
- `src/data.py`: pembacaan `data/heart.csv`, kamus fitur, pemformat angka Indonesia, penghapusan duplikat, pembagian data 80/20, dan SMOTE.
- `src/models.py`: pelatihan enam skenario model, penelusuran jalur keputusan, penghitungan suara hutan, dan pemeriksaan kebocoran data uji.
- `src/diagram.py`: penghitungan tata letak pohon dan pembuatan diagram Altair interaktif.
- `tests/test_reproduction.py`: pengujian otomatis yang mencocokkan metrik model, jalur penelusuran, tata letak, dan grafik.

## Pemasangan dependensi

Gunakan Python 3.10 atau lebih baru. Pasang paket yang terdaftar di `requirements.txt`:

### Windows (PowerShell)
```bash
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Linux dan macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Aplikasi ini diverifikasi pada Python 3.12.3 dengan `scikit-learn` 1.9.1, `imbalanced-learn` 0.14.2, `streamlit` 1.67.0, dan `altair` 6.3.0.

## Menjalankan aplikasi

```bash
streamlit run app.py
```

Pengaturan bawaan menggunakan data setelah duplikat dihapus (302 baris unik dari 1.025 baris asli) agar hasil tidak bias oleh baris kembar yang tersebar di data latih dan uji. Opsi data mentah tetap tersedia di pengaturan model sebagai perbandingan pembelajaran.

## Menjalankan pengujian

```bash
pytest
```
