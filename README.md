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

Jalankan pengujian dari direktori proyek dengan `uv run python -m unittest discover -s tests`.

## Lingkungan dan model

Proyek menggunakan CPython 3.12. Versi lengkap terkunci di [uv.lock](uv.lock) dengan dependensi langsung di [pyproject.toml](pyproject.toml). Lingkungan pengujian menggunakan Python 3.12.13, OpenCV 4.14, NumPy 2.3.5, scikit-learn 1.8, joblib 1.6, Pillow 12.3, Matplotlib 3.11.2, PyYAML 6.0.5, threadpoolctl, PyTorch 2.9.1, torchvision 0.24.1, dan Ultralytics 8.3.251. Pada Linux x86-64, uv mengambil PyTorch dari indeks CUDA 12.6. Paket ini juga mendukung inferensi CPU.

| Masalah | Metode klasik | YOLO |
| --- | --- | --- |
| Gestur | CLAHE, HOG, RootSIFT, kosakata visual, SVM RBF | Detektor 3 kelas |
| Kartu | Segmentasi HSV, koreksi perspektif, HOG, kepadatan dan warna tinta, SVM linear | Detektor 52 kelas dengan kotak seluruh kartu |

Setiap nama berkas diawali `rock-paper-scissors` atau `playing-cards`. Akhiran `-classical.joblib` menyimpan pengklasifikasi beserta kosakata bila digunakan. Berkas `-yolo.pt` memuat bobot hasil penyesuaian dari [YOLO11n COCO](https://docs.ultralytics.com/models/yolo11/). Berkas `-yolo.json` berisi resolusi, ambang skor terpilih pada data validasi, dan IoU NMS. Label kartu menggabungkan nilai dan simbol, misalnya `10D` untuk sepuluh wajik dan `AS` untuk as sekop.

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

### Pelatihan ulang

Perintah ini mengganti artefak di `out/models/`. Simpan salinan model yang ingin dipertahankan sebelum menjalankannya. Pelatihan YOLO mengambil bobot awal umum dari rilis Ultralytics saat pertama kali diperlukan. Gunakan `--device cpu` jika perlu menjalankan pelatihan pada CPU.

```sh
uv run python -m scripts.train_classical rock-paper-scissors
uv run python -m scripts.train_classical playing-cards
uv run python -m scripts.train_yolo rock-paper-scissors --device 0
uv run python -m scripts.train_yolo playing-cards --device 0
uv run python -m scripts.evaluate rock-paper-scissors --calibrate-only
uv run python -m scripts.evaluate playing-cards --calibrate-only
```

Langkah kalibrasi memilih ambang skor pada `valid` sebelum aplikasi atau pengujian memakai bobot baru. Seluruh pembaruan bobot dan penyesuaian transformasi memakai `train`. Pelatihan menyimpan riwayat pada `out/runs/train/`. Hasil pelatihan dapat sedikit berubah karena urutan pemrosesan paralel, cache RAM, dan perangkat keras.

### Pengujian video

```sh
uv run python -m scripts.evaluate_extra rock-paper-scissors
uv run python -m scripts.evaluate_extra playing-cards
```

Kedua klip dibuat dengan `uv run python -m scripts.extra_media` dari sumber di `dataset/extras/sources/`. Masing-masing memiliki 432 bingkai sintetis pada 15 fps. Berkas CSV pendamping berisi nomor bingkai, sumber, label aktual, dan kondisi. Pengujian mencakup kondisi normal, redup, miring, jauh, latar berpola, dan gerak. Hasil tambahan tersimpan terpisah di [out/extra](out/extra). Kamera fisik belum tersedia di lingkungan WSL pengujian.

- Citra tangan karya Laurence Moroney berasal dari [Rock, Paper, Scissors](https://www.tensorflow.org/datasets/catalog/rock_paper_scissors), melalui [arsip uji berlisensi CC BY 2.0](https://huggingface.co/datasets/jerpint/rock-paper-scissors/blob/main/rps-test-set.zip). Program memakai berkas `test{kelas}01-00.png` dan `test{kelas}02-00.png` untuk tiap kelas, menghilangkan latar, dan memvariasikan posisi, skala, pencahayaan, rotasi serta pengaburan. [Lisensi CC BY 2.0](https://creativecommons.org/licenses/by/2.0/)
- Empat kartu pola Inggris dari Wikimedia Commons berlisensi CC0 dikonversi ke PNG. [10D](https://commons.wikimedia.org/wiki/File:English_pattern_10_of_diamonds.svg) · [6C](https://commons.wikimedia.org/wiki/File:English_pattern_6_of_clubs.svg) · [AS](https://commons.wikimedia.org/wiki/File:English_pattern_ace_of_spades.svg) · [KH](https://commons.wikimedia.org/wiki/File:English_pattern_king_of_hearts.svg)
- Dua kartu lain berasal dari [7S karya Byron Knoll, domain publik](https://commons.wikimedia.org/wiki/File:7_of_spades.svg) dan [QH karya GR8DAN, CC0](https://commons.wikimedia.org/wiki/File:A_Queen_of_Hearts_playing_card.jpg). Semua kartu diposisikan pada latar sintetis dengan variasi kondisi yang sama.

## Laporan

[Laporan PDF](docs/13523011_Tugas4_IF4073.pdf) disusun dengan XeLaTeX. Untuk memperbarui halaman sampul, simpan foto di `docs/figures/13523011.jpg`. Untuk mengisi pranala repositori, buat `docs/repository.tex` dengan isi `\renewcommand{\repository}{\url{https://github.com/pemilik/repositori}}`. Kompilasi dari direktori `docs/` dengan `latexmk -xelatex -jobname=13523011_Tugas4_IF4073 main.tex`.

## Hasil uji resmi

| Masalah | Metode | Benar | Akurasi | F1 makro | Rerata CPU | mAP50 | mAP50–95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gestur | Klasik | 41/69 | 59,42% | 0,5920 | 22,35 ms | — | — |
| Gestur | YOLO11n | 63/69 | 91,30% | 0,9197 | 22,59 ms | 0,8847 | 0,5819 |
| Kartu | Klasik | 512/520 | 98,46% | 0,9892 | 6,88 ms | — | — |
| Kartu | YOLO11n | 520/520 | 100,00% | 1,0000 | 32,21 ms | 0,9950 | 0,9946 |

Waktu diukur pada AMD Ryzen 5 5600H setelah pemanasan, mulai dari piksel yang sudah dibaca hingga prediksi tersedia. Semua anotasi resmi dipertahankan, termasuk `test_00059.jpg` pada gestur yang memperlihatkan ikan dan anemon dengan label `scissors`.
