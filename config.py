"""
Konfigurasi aplikasi PRAKIRA.
Ubah nilai di file ini untuk mengganti nama instansi, logo, warna, dan dataset.
"""

# ---------- Identitas ----------
APP_NAME = "PRAKIRA"
APP_TAGLINE = "Prediksi Curah Hujan SARIMA · SARIMAX · LSTM"

# Instansi / perusahaan (tampil di atas sidebar). Ganti sesuai kebutuhan.
ORG_NAME = "NAMA INSTANSI"
ORG_SUBTITLE = "Nama Lengkap Instansi / Perusahaan"

# Pembuat aplikasi (tampil di footer setiap halaman)
AUTHOR_NAME = "Febriyansyah"
LICENSE_URL = "https://opensource.org/license/mit"

# Logo: cukup timpa file di folder assets/ dengan logo baru (format PNG).
ORG_LOGO_PATH = "assets/logo_org.svg"   # logo instansi (PNG/SVG)
APP_LOGO_PATH = "assets/logo_app.svg"   # logo aplikasi PRAKIRA (PNG/SVG)

# ---------- Warna ----------
PRIMARY = "#1A56DB"        # biru tombol / menu aktif
SIDEBAR_BG = "#0F2440"     # biru gelap sidebar
ACTUAL_COLOR = "#2563EB"   # garis data aktual
PRED_COLOR = "#F97316"     # garis prediksi

# ---------- Dataset bawaan ----------
DEFAULT_DATA_PATH = "data/ERA5_DANAU_BATUR_2016-2025.csv"
DATASET_LABEL = "ERA5 Danau Batur"
DATASET_SOURCE = "ERA5 Reanalysis (ECMWF / Copernicus)"
TARGET_COLUMN = "RR"       # kolom curah hujan (mm)

# ---------- Model ----------
SEASONAL_PERIOD = 12       # data bulanan -> musiman 12 bulan
TEST_START = "2024-01-01"  # data uji mulai bulan ini
MAX_UPLOAD_MB = 50

# Model yang tersedia & warna garis prediksinya di halaman Perbandingan Model
MODELS = ["SARIMA", "SARIMAX", "LSTM"]
MODEL_COLORS = {"SARIMA": "#F97316", "SARIMAX": "#10B981", "LSTM": "#A855F7"}
DEFAULT_MODEL = "SARIMA"

# SARIMAX: variabel eksogen bawaan (korelasi tertinggi dengan RR: CC 0,91 · RH 0,83).
# Prakiraan ke depan memakai klimatologi eksogen (rata-rata bulan yang sama).
EXOG_DEFAULT = ["CC", "RH"]
# Eksogen periode uji: "klimatologi" (realistis, setara kondisi forecast) atau "aktual" (observasi).
EXOG_TEST_MODE = "klimatologi"

# LSTM (PyTorch) - hyperparameter bawaan
LSTM_DEFAULT = dict(window=12, hidden=32, layers=1, dropout=0.2, epochs=300, lr=0.01,
                    n_models=5, seed=42)

# ---------- Klasifikasi BMKG (curah hujan bulanan) ----------
# Kategori (mm/bulan): Rendah < 100, Menengah 100-300, Tinggi 300-500, Sangat Tinggi > 500
CAT_BOUNDS = [(100, "Rendah", "#B45309"), (300, "Menengah", "#0891B2"),
              (500, "Tinggi", "#2563EB"), (float("inf"), "Sangat Tinggi", "#7C3AED")]
# Sifat hujan terhadap normal klimatologi: Bawah Normal < 85 %, Normal 85-115 %, Atas Normal > 115 %
SIFAT_LOW, SIFAT_HIGH = 85, 115
