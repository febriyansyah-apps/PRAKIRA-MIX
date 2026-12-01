# PRAKIRA – Prediksi Curah Hujan Berbasis SARIMA

Dashboard Streamlit untuk analisis dan prediksi curah hujan bulanan Danau Batur
(data ERA5 harian 2016–2025, diagregasi menjadi 120 data bulanan).

## Fitur
Dashboard · Upload Data (CSV/XLSX) · Praproses · Analisis Time Series · Uji ADF ·
Identifikasi Model (ACF/PACF + Auto ARIMA) · Pelatihan · Evaluasi (MAE, RMSE, MAPE, sMAPE, R²) ·
Forecast + interval 95% · Visualisasi · Ekspor CSV/Excel · Riwayat Prediksi · Pengaturan

- **Dashboard interaktif**: filter rentang tahun, lapisan grafik (rata-rata 12 bulan, fitted,
  prakiraan), horizon prakiraan, dan klik batang tahunan untuk melihat rincian bulanan.
- **Peringatan dini**: setiap bulan prakiraan diberi kategori curah hujan BMKG
  (Rendah/Menengah/Tinggi/Sangat Tinggi), sifat hujan terhadap normal, dan status
  waspada hujan lebat/longsor atau kekeringan.
- **Mode terang & gelap**: tombol *Mode gelap* di sidebar (atau menu Pengaturan).
  Pilihan disimpan di browser.
- **Responsif**: tampilan menyesuaikan desktop, tablet, dan ponsel.
- **Link langsung per halaman**: misalnya `http://localhost:8501/?page=Evaluasi Model`.

## Menjalankan di komputer
```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Buka http://localhost:8501

> Setelah mengubah file di `utils/` atau `.streamlit/`, hentikan server (Ctrl+C) lalu jalankan
> ulang agar perubahan terbaca.

## Struktur
```
app.py              # aplikasi utama (semua halaman)
config.py           # nama instansi, pembuat, logo, warna, dataset, klasifikasi BMKG
utils/data.py       # baca & praproses data
utils/model.py      # ADF, Auto ARIMA, SARIMA, evaluasi, forecast
utils/ui.py         # CSS, ikon, tema terang/gelap & komponen tampilan
assets/             # logo_org.svg (instansi), logo_app.svg (aplikasi)
data/               # dataset bawaan
.streamlit/config.toml  # tema terang & gelap
LICENSE             # Lisensi MIT
```

## Mengganti logo / nama instansi
1. Timpa `assets/logo_org.svg` dengan logo baru (SVG atau PNG persegi; jika PNG, sesuaikan
   `ORG_LOGO_PATH` di `config.py`).
2. Ubah `ORG_NAME` dan `ORG_SUBTITLE` di `config.py`.
3. Commit & push — Streamlit Cloud otomatis memperbarui aplikasi.

## Deploy (Streamlit Community Cloud)
share.streamlit.io → Create app → pilih repo ini, branch `main`, file `app.py`
→ Advanced settings: Python 3.12 → Deploy.

## Pembuat
**Febriyansyah**

## Lisensi
Dirilis di bawah [Lisensi MIT](LICENSE) © 2026 Febriyansyah.
