# Pengenalan Objek · IF4073

Aplikasi Python untuk mengenali gestur batu, gunting, dan kertas serta 52 kartu remi dalam satu antarmuka. Pengguna dapat membandingkan metode klasik dan deteksi YOLO11n pada citra yang sama. Mode YOLO juga menerima video dan webcam.

Muhammad Ra'if Alkautsar · 13523011 · Semester I 2026/2027

## Menjalankan aplikasi

Gunakan [uv](https://docs.astral.sh/uv/) dan lingkungan desktop dengan dukungan Tk. Jalankan dari direktori proyek.

```sh
uv sync --locked
uv run startup.py
```

Berkas di `out/models/` sudah memuat parameter inferensi dan model hasil pelatihan. Aplikasi dapat dijalankan langsung setelah instalasi. Direktori `dataset/IF4073-Tugas4-Dataset/` hanya diperlukan untuk melatih ulang atau mereproduksi pengujian resmi.

1. Pilih **Gestur batu, gunting, kertas** atau **Kartu remi**.
2. Pilih **Metode klasik** atau **YOLO**, tekan **Buka citra**, lalu **Kenali**. Gunakan satu objek yang terlihat jelas dalam setiap citra.
3. Amati hasil antara atau kotak deteksi di panel kanan. Label dan waktu pemrosesan ditampilkan di bawah kedua panel. Ubah metode dan tekan **Kenali** lagi untuk membandingkan hasil pada citra yang sama.
4. Untuk video, pilih **YOLO** dan tekan **Buka video**. Coba [klip gestur](dataset/extras/rock-paper-scissors.mp4) atau [klip kartu](dataset/extras/playing-cards.mp4) sesuai permasalahan. Tombol **Webcam** membaca kamera sistem dan **Stop** menghentikan aliran.

Perintah berikut menjalankan aplikasi dengan GPU CUDA pertama dan kamera berindeks 0. Konfigurasi bawaan memakai CPU dan kamera 0.

```sh
uv run startup.py --device 0 --camera 0
```

Tkinter membutuhkan layar grafis. Di WSL, gunakan WSLg dan pastikan kamera dapat diakses oleh OpenCV di Linux untuk memakai webcam. Video MP4 dapat diputar langsung dari aplikasi.

![Tampilan pengenalan kartu](docs/figures/gui-yolo.png)

## Struktur proyek

| Lokasi | Isi |
| --- | --- |
| `startup.py` | Titik masuk aplikasi |
| `gui/` | Tampilan Tkinter dan kontrol kamera |
| `src/recognition/` | Metode klasik, YOLO, dan penggambaran deteksi |
| `src/utils/` | Pembacaan citra dan anotasi dataset |
| `dataset/` | Dataset resmi dan klip pengujian tambahan |
| `scripts/` | Pelatihan, kalibrasi, evaluasi, dan pembuatan video |
| `out/` | Model siap pakai, hasil evaluasi, dan rekaman pelatihan |
| `docs/` | Laporan PDF, sumber LaTeX, dan spesifikasi tugas |
| `tests/` | Uji inferensi untuk empat kombinasi masalah dan metode |

## Reproduksi percobaan

Ekstrak [arsip resmi IF4073](https://drive.google.com/file/d/1sTB3JpPP7eVHg7659SNgtWsWFWUbVuyT/view) ke `dataset/`. Gunakan struktur berikut untuk kedua masalah.

```text
dataset/IF4073-Tugas4-Dataset/
├── playing-cards/
│   ├── data.yaml
│   ├── train/{images,labels,annotations.csv}
│   ├── valid/{images,labels,annotations.csv}
│   └── test/{images,labels,annotations.csv}
└── rock-paper-scissors/
    ├── data.yaml
    ├── train/{images,labels,annotations.csv}
    ├── valid/{images,labels,annotations.csv}
    └── test/{images,labels,annotations.csv}
```

Pengujian dengan model dan ambang yang disertakan dapat disimpan di direktori terpisah agar hasil laporan tetap tersedia.

```sh
uv run python -m scripts.evaluate rock-paper-scissors --skip-calibration --output out/runs/reproduction
uv run python -m scripts.evaluate playing-cards --skip-calibration --output out/runs/reproduction
```

Setiap perintah melakukan pemanasan, mengukur kedua metode pada citra yang sama, lalu menjalankan validasi deteksi YOLO pada bagian uji. Satu prediksi dengan skor tertinggi dipakai untuk pengenalan. Semua kotak hasil pascapemrosesan standar dipakai untuk mAP. Hasil mencakup waktu per citra, akurasi, F1 makro, matriks, sampel visual, mAP50, dan mAP50–95. Kolom **Gagal** menampung citra tanpa prediksi. Berkas hasil pengujian utama tersedia di [out/results](out/results).