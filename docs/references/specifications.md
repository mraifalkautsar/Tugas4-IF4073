Program Studi Teknik Informatika  
Sekolah Teknik Elektro dan Informatika  
Institut Teknologi Bandung

Tugas 4 IF4073 Pemrosesan Citra Digital, Semester I tahun 2026/2027  
**Pengenalan Objek dengan Metode Klasik dan *Deep Learning***

**Batas pengumpulan 		:** Sabtu, 19 Desember 2026, 23.59 WIB  
**Tempat pengumpulan 	:** [Form Pengumpulan](https://forms.gle/ZS8UpfWRPwqGRkHn7)  
**Anggota kelompok 		:** 2 orang (1 orang apabila ada sisa)  
**Sheets kelompok		:** [Sheets Kelompok](https://docs.google.com/spreadsheets/d/19hqntoTdCuHoW3FnYapjipTw7Ik_bUdukvNuJe601lM/edit?usp=sharing)

# **Gambaran Tugas**

Pada Tugas 4 ini, setiap kelompok diminta membuat satu aplikasi pengenalan objek (*object recognition*) untuk dua permasalahan, yaitu pengenalan gestur batu, gunting, dan kertas (*rock-paper-scissors*) serta pengenalan kartu remi (*playing cards*). Masing-masing permasalahan diselesaikan dengan metode klasik dan metode *deep learning* menggunakan YOLO.

Metode klasik memanfaatkan teknik pengolahan citra digital dan ekstraksi fitur atau pengenalan objek yang telah dipelajari dalam kuliah. Pada metode *deep learning*, model YOLO dilatih ulang untuk melakukan pendeteksian dan pengenalan objek. Hasil kedua pendekatan dibandingkan untuk mengetahui kelebihan dan keterbatasannya pada berbagai kondisi citra.

Seluruh program pada tugas ini disatukan dalam satu GUI sesuai ketentuan pengerjaan.

# **Spesifikasi dan Ketentuan Program**

## **A. Ketentuan Umum**

1. Seluruh program pada tugas ini, termasuk metode klasik, metode *deep learning* menggunakan YOLO, dan GUI, wajib dibuat menggunakan bahasa pemrograman Python. Pengelolaan dependensi dan lingkungan Python wajib menggunakan uv sebagai *package manager*.  
2. Penggunaan *library* Python seperti OpenCV, NumPy, scikit-image, scikit-learn, dan Ultralytics diperbolehkan. Fungsi yang telah tersedia pada *library* untuk pengolahan citra, ekstraksi fitur, dan klasifikasi boleh digunakan.  
3. Untuk metode klasik, gunakan teknik pengenalan objek yang telah dipelajari dalam kuliah, seperti *Scale-Invariant Feature Transform* (SIFT), *Local Binary Pattern* (LBP), *Histogram of Oriented Gradients* (HOG), dan Viola-Jones. Bebas memilih satu metode atau kombinasi beberapa metode sesuai karakteristik objek. Tidak wajib menggunakan seluruh metode tersebut.  
4. Teknik pengolahan citra lainnya, seperti segmentasi, deteksi tepi, operasi morfologi, dan *template matching*, dapat digunakan sebagai penunjang. Penggunaan metode klasifikasi *machine learning* klasik (misalnya SVM atau KNN) diperbolehkan. Model *deep learning* tidak boleh digunakan pada bagian B dan C.  
5. Jelaskan alasan pemilihan metode klasik untuk masing-masing permasalahan, kaitannya dengan karakteristik objek, serta kelebihan dan kekurangannya pada laporan.  
6. Semua program disatukan dalam satu GUI berbasis Python. GUI dapat menerima citra masukan, memilih permasalahan dan metode, serta menampilkan hasil pengenalan dan waktu pemrosesan.  
7. *Library* GUI Python dapat dipilih secara bebas, misalnya Tkinter, PySide6, atau PyQt.  
8. Seluruh kelompok wajib menggunakan satu arsip *dataset* resmi yang disediakan oleh asisten untuk kedua permasalahan, yaitu rock-paper-scissors dan playing-cards. Kedua *dataset* dalam arsip tersebut sudah dibagi ke dalam *train*, *valid*, dan *test* dengan proporsi 70:20:10. *Dataset* berisi 5.890 citra dan dilengkapi anotasi YOLO TXT, annotations.csv, serta data.yaml untuk masing-masing permasalahan. Tidak perlu membagi *dataset* ulang. Unduh *dataset* melalui [IF4073-Tugas4-Dataset.zip](https://drive.google.com/file/d/1sTB3JpPP7eVHg7659SNgtWsWFWUbVuyT/view?usp=sharing). Rincian *dataset* terdapat pada bagian B dan C, serta ketentuan penggunaannya pada bagian E.

## **B. Pengenalan Gestur Batu, Gunting, dan Kertas dengan Metode Klasik**

### **Deskripsi**

Permainan batu, gunting, dan kertas menggunakan tiga gestur tangan yang memiliki bentuk dan karakteristik berbeda. Pada bagian ini, buat program untuk mengenali gestur tangan dari sebuah citra menggunakan metode klasik sesuai ketentuan pada bagian A.

### 

### **Ketentuan Implementasi**

1. Program menerima masukan berupa satu citra yang berisi satu gestur tangan yang terlihat jelas. Program harus mampu memproses citra dengan karakteristik latar belakang yang terdapat pada *dataset* wajib.  
2. Program mengenali tiga kelas gestur: batu (*rock*), gunting (*scissors*), dan kertas (*paper*).  
3. Lakukan *preprocessing*, pemisahan objek dari latar belakang apabila diperlukan, ekstraksi fitur atau pengenalan objek, dan klasifikasi menggunakan metode yang dipilih.  
4. Tampilkan citra masukan, hasil pemrosesan antara yang relevan (misalnya hasil segmentasi atau visualisasi fitur), dan label gestur yang dikenali.

### 

### **Pengujian**

1. Uji program pada ketiga kelas gestur menggunakan data uji yang sama dengan bagian YOLO sesuai ketentuan bagian E.  
2. Tampilkan contoh hasil pengenalan yang benar dan salah serta analisis faktor yang memengaruhi hasilnya.

### 

### **Contoh *Input* dan *Output***

![][image1]

### 

### ***Dataset***

Gunakan folder rock-paper-scissors yang sudah tersedia beserta pembagian *train*, *valid*, dan *test* dalam arsip *dataset* wajib pada bagian A. *Dataset* berisi 690 citra dari 3 kelas dengan pembagian 483 citra pelatihan (161 per kelas), 138 citra validasi (46 per kelas), dan 69 citra pengujian (23 per kelas). Setiap citra memiliki satu anotasi *bounding box*.

Sumber *dataset*: [Roboflow Rock Paper Scissors SXSW v1](https://universe.roboflow.com/roboflow-58fyf/rock-paper-scissors-sxsw/dataset/1). Gunakan versi yang telah disiapkan oleh asisten, bukan mengunduh dan membagi ulang *dataset* sumber.

## **C. Pengenalan Kartu Remi dengan Metode Klasik**

### **Deskripsi**

Kartu remi standar terdiri atas 52 kartu tanpa Joker. Setiap kombinasi *rank* (nilai kartu) dan *suit* (jenis simbol) merupakan satu kelas kartu yang berbeda. Pada bagian ini, buat program yang dapat mengenali identitas kartu secara utuh dari 52 kelas menggunakan metode klasik sesuai ketentuan pada bagian A. Pengenalan dapat memanfaatkan bentuk, warna, tekstur, pola, atau simbol yang terdapat pada citra kartu.

### 

### **Ketentuan Implementasi**

1. Program menerima masukan berupa satu citra berisi satu kartu remi yang menghadap ke atas, terlihat utuh, dan memiliki *rank* serta *suit* yang dapat dibaca. Program harus mampu memproses citra dengan karakteristik latar belakang yang terdapat pada *dataset* wajib.  
2. Program dapat mengenali seluruh 52 kelas kartu standar tanpa Joker, yang terdiri atas kombinasi 13 *rank* (A, 2–10, J, Q, K) dan 4 *suit* (hearts/hati, diamonds/wajik, clubs/keriting, spades/sekop). Gunakan satu label kelas untuk setiap kartu sesuai pemetaan kelas pada *dataset*, misalnya AH untuk As hati dan KS untuk Raja sekop.  
3. Gunakan metode klasik yang sesuai untuk mengenali kelas kartu. Deteksi kontur, koreksi orientasi/perspektif, ekstraksi area simbol, dan *template matching* dapat digunakan apabila diperlukan. Pengenalan *rank* dan *suit* secara terpisah tidak diwajibkan.  
4. Tampilkan citra masukan, hasil pemrosesan antara yang relevan, serta hasil pengenalan berupa satu label kelas kartu dari 52 kelas.

### 

### **Pengujian**

1. Uji program pada data uji kartu remi yang sama dengan bagian YOLO sesuai ketentuan bagian E.  
2. Tampilkan contoh hasil pengenalan yang benar dan salah serta analisis faktor yang menyebabkan kesalahan klasifikasi kartu.

### 

### **Contoh *Input* dan *Output***

![][image2]

### 

### ***Dataset***

Gunakan folder playing-cards yang sudah tersedia beserta pembagian *train*, *valid*, dan *test* dalam arsip *dataset* wajib pada bagian A. *Dataset* sintetis berisi 5.200 citra dari 52 kelas dengan pembagian 3.640 citra pelatihan (70 per kelas), 1.040 citra validasi (20 per kelas), dan 520 citra pengujian (10 per kelas). Setiap citra memiliki satu anotasi *bounding box* yang mencakup seluruh kartu dan satu label kelas kartu. Tidak terdapat anotasi *bounding box* terpisah untuk *rank* dan *suit*.

*Dataset* kartu remi dihasilkan menggunakan [playing-card-concept-generator](https://github.com/JackFurby/playing-card-concept-generator). Referensi metode klasik: [OpenCV Playing Card Detector](https://github.com/EdjeElectronics/OpenCV-Playing-Card-Detector).

## **D. Pengenalan Objek dengan *Deep Learning* Menggunakan YOLO**

### **Deskripsi**

YOLO (*You Only Look Once*) merupakan metode *object detection* yang dapat menentukan lokasi dan kelas objek pada citra. Pada bagian ini, buat kembali sistem pengenalan gestur batu, gunting, dan kertas serta kartu remi menggunakan *pretrained* model YOLO sebagai pembanding terhadap metode klasik.

### 

### **Ketentuan Implementasi**

1. Gunakan *pretrained* model YOLO untuk kedua permasalahan, dengan kelas target yang sama seperti pada bagian B dan C. Versi dan varian model YOLO bebas ditentukan. Gunakan model *pretrained* umum, bukan model yang telah dilatih khusus pada *dataset* atau kelas target tugas ini.  
2. Lakukan *transfer learning* atau *fine-tuning* menggunakan *train set* dari *dataset* wajib pada bagian A. Gunakan *validation set* hanya untuk pemilihan model, *checkpoint*, dan parameter, bukan untuk melatih atau memperbarui bobot model. Gunakan anotasi dalam format YOLO dan konfigurasi data.yaml yang tersedia. Hasil inferensi harus terintegrasi dengan GUI utama berbasis Python.  
3. Program menerima citra masukan dan menampilkan hasil deteksi berupa *bounding box*, label kelas, dan *confidence score*. Untuk kartu remi, YOLO mendeteksi kartu secara utuh dengan satu *bounding box* dan satu label dari 52 kelas kartu. Pendeteksian *rank* dan *suit* menggunakan *bounding box* terpisah tidak diperlukan.  
4. Jelaskan alasan pemilihan model, penggunaan *dataset* dan pembagian data yang telah ditentukan, konfigurasi pelatihan, serta parameter inferensi (misalnya *confidence threshold* dan *IoU threshold*) pada laporan.

### 

### **Pengujian**

1. Uji kedua model YOLO menggunakan data uji yang sama dengan metode klasik untuk setiap permasalahan.  
2. Tampilkan hasil deteksi yang benar, salah klasifikasi, dan gagal deteksi. Laporkan hasil evaluasi deteksi sesuai bagian E.

### 

### **Referensi**

1. *Dataset* gestur batu, gunting, dan kertas: gunakan *dataset* wajib sesuai bagian A dan B.  
2. *Dataset* kartu remi: gunakan *dataset* wajib sesuai bagian A dan C.  
3. Dokumentasi YOLO *Object Detection*:   
   [https\://docs.ultralytics.com/tasks/detect/](https://docs.ultralytics.com/tasks/detect/)

### 

## **E. Analisis Perbandingan Metode Klasik dan *Deep Learning***

### **Ketentuan Pengujian**

1. Untuk masing-masing permasalahan, gunakan seluruh citra pada *test set* *dataset* wajib yang sama untuk metode klasik dan YOLO, yaitu 69 citra gestur dan 520 citra kartu remi. Laporkan hasil pengujian secara terpisah untuk setiap permasalahan.  
2. Gunakan pembagian *train*, *valid*, dan *test* yang telah disediakan tanpa mengubah keanggotaan split. Data pelatihan digunakan untuk melatih model, membangun *template*, dan menentukan fitur. Data validasi hanya digunakan untuk pemilihan metode, model, dan parameter, bukan untuk pelatihan, pembaruan bobot, *fitting* transformasi atau penambahan *template*. Data uji hanya digunakan untuk evaluasi akhir. Augmentasi untuk menambah data pelatihan hanya boleh diterapkan pada *train set*.  
3. Data eksternal tidak boleh digunakan untuk pelatihan atau pemilihan parameter pada eksperimen wajib. Anotasi data pelatihan boleh digunakan untuk menyiapkan *template* atau melatih model. Pada saat inferensi data uji, program hanya menerima citra sebagai masukan. Nama berkas, urutan citra, label kelas, anotasi *bounding box*, serta metadata lain yang mengungkap identitas atau lokasi objek tidak boleh digunakan untuk menentukan prediksi. Anotasi *test set* hanya digunakan untuk evaluasi.  
4. Selain evaluasi pada *test set* wajib, pengujian tambahan menggunakan citra yang diperoleh secara mandiri diperbolehkan, misalnya pada variasi pencahayaan, orientasi, jarak kamera, latar belakang, derau, blur, atau objek yang tertutup sebagian. Laporkan hasil pengujian tambahan secara terpisah dari hasil *dataset* wajib.  
5. Khusus untuk perhitungan *accuracy*, *macro F1-score*, dan *confusion matrix* pengenalan kelas, tentukan satu prediksi kelas per citra. Jika YOLO menghasilkan lebih dari satu deteksi setelah menerapkan *confidence threshold* yang ditentukan pada data validasi, gunakan prediksi dengan confidence tertinggi. Kegagalan deteksi atau pengenalan dihitung sebagai prediksi salah. Jangan mengabaikan citra tersebut. 

### 

### **Metrik Evaluasi**

1. Hitung *accuracy*, *macro F1-score*, dan *confusion matrix* untuk kedua metode pada kedua permasalahan. Untuk *macro F1-score*, gunakan seluruh kelas target. Masukkan kegagalan pengenalan sebagai prediksi tidak berhasil agar tetap dihitung dalam evaluasi.  
2. Untuk kartu remi, hitung *accuracy* dan *macro F1-score* berdasarkan 52 kelas kartu utuh. Prediksi dinyatakan benar apabila label kelas kartu sesuai dengan *ground truth*. Evaluasi *rank* dan *suit* secara terpisah tidak diwajibkan.  
3. Ukur waktu pemrosesan kedua metode pada perangkat yang sama dan dengan prosedur pengukuran yang konsisten, mencakup *preprocessing* dan inferensi/pengenalan, tanpa waktu pelatihan dan pemuatan model.  
4. Khusus YOLO, laporkan mAP50 dan mAP50–95 pada data uji dengan anotasi *bounding box* menggunakan prosedur evaluasi *object detection* standar. Gunakan seluruh hasil deteksi yang dihasilkan oleh prosedur evaluasi tersebut setelah *postprocessing* standar, tanpa membatasi jumlah prediksi menjadi satu per citra. Metrik ini digunakan untuk mengevaluasi deteksi, bukan sebagai pengganti *accuracy* pengenalan.

### 

### **Analisis Hasil**

1. Tabulasikan hasil pengujian dan bandingkan kinerja metode klasik dengan YOLO untuk setiap permasalahan.  
2. Analisis contoh prediksi benar dan salah serta kondisi yang memengaruhi kinerja masing-masing metode. Jelaskan kelebihan, kekurangan, dan kondisi penggunaan yang sesuai untuk kedua metode berdasarkan hasil pengujian.

## **F. Bonus**

### **Pengenalan Objek Secara *Real-Time* (15 poin)**

Kembangkan sistem pengenalan objek berbasis YOLO agar dapat melakukan pendeteksian dan pengenalan objek secara *real-time* menggunakan kamera atau *webcam*.

1. Implementasikan pengenalan gestur batu, gunting, dan kertas secara *real-time*.  
2. Implementasikan pengenalan kartu remi secara *real-time* dengan *bounding box* pada seluruh kartu dan label kelas kartu.  
3. Tampilkan hasil deteksi berupa *bounding box*, label kelas, dan *confidence score* pada tampilan kamera.  
4. Uji pada berbagai kondisi, misalnya variasi pencahayaan, orientasi, jarak terhadap kamera, latar belakang, dan pergerakan objek.  
5. Dokumentasikan dan analisis kondisi ketika model gagal mendeteksi objek atau menghasilkan klasifikasi yang salah untuk masing-masing permasalahan.  
6. Nilai bonus hanya diberikan apabila seluruh ketentuan bonus diimplementasikan untuk kedua permasalahan, yaitu pengenalan gestur batu, gunting, dan kertas serta pengenalan kartu remi.

# **Pengumpulan**

Pengumpulan dilakukan melalui [Google Form](https://forms.gle/ZS8UpfWRPwqGRkHn7) sebelum Sabtu, 19 Desember 2026, Pukul 23.59 WIB.

## **Repositori Perangkat Lunak**

Repositori GitHub harus memuat:

1. Kode sumber seluruh program dan GUI, beserta model yang telah dilatih dan seluruh artefak yang dibutuhkan untuk inferensi, seperti bobot YOLO, *classifier*, *template*, konfigurasi, dan hasil *fitting* *preprocessing* apabila digunakan. Model dan artefak dapat disimpan di repositori atau melalui pranala unduhan yang dapat diakses asisten. Program harus dapat dijalankan tanpa pelatihan ulang.  
2. README yang minimal berisi:  
   1. Nama dan deskripsi singkat program.  
   2. Dependensi yang diperlukan, termasuk versi Python, *library*, dan model yang digunakan. Sertakan berkas pyproject.toml dan uv.lock untuk mereproduksi lingkungan program.  
   3. Tata cara menjalankan program. Jelaskan langkah instalasi dependensi dengan uv sync dan eksekusi program melalui uv run.  
3. Citra/video tambahan yang dicari sendiri dan digunakan untuk pengujian.

## **Laporan**

Laporan diunggah dalam format PDF dengan nama NIM1\_NIM2\_Tugas4\_IF4073.pdf. Laporan minimal berisi:

1. *Cover* laporan yang mencantumkan judul tugas, kode mata kuliah, nama dan NIM seluruh anggota kelompok, serta foto seluruh anggota kelompok.  
2. Deskripsi singkat program.  
3. Teori singkat mengenai pengenalan objek, metode klasik yang dipilih (misalnya SIFT, LBP, HOG, dan/atau Viola–Jones), serta *deep learning* menggunakan YOLO.  
4. Perancangan dan implementasi program, yang mencakup:  
   1. Struktur program, *screenshot* GUI, dan alur penggunaan GUI.  
   2. Penjelasan tahapan metode klasik untuk pengenalan gestur batu, gunting, dan kertas, termasuk alasan pemilihan metode dan parameter yang digunakan.  
   3. Penjelasan tahapan metode klasik untuk pengenalan kartu remi, termasuk alasan pemilihan metode dan parameter yang digunakan.  
   4. Penjelasan *pretrained* model YOLO, alasan pemilihan model, proses *transfer learning*/*fine-tuning*, *dataset*, pembagian data, dan konfigurasi pelatihan untuk kedua permasalahan.  
   5. Penjelasan rancangan evaluasi perbandingan kedua metode dan implementasi pendeteksian *real-time* apabila bonus dikerjakan.  
5. Pengujian program dan analisis hasil. Untuk setiap bagian, tampilkan dan analisis secara rinci:  
   1. Sampel citra/video masukan dan hasil pengenalan yang representatif untuk setiap permasalahan dan metode, termasuk contoh prediksi benar serta beberapa kesalahan klasifikasi atau kegagalan deteksi apabila ditemukan. Analisis penyebab kesalahan berdasarkan sampel tersebut. Tidak perlu menampilkan seluruh citra *test set* pada laporan. Hasil evaluasi wajib tetap dihitung menggunakan seluruh *test set* dan dilaporkan terpisah dari pengujian tambahan.  
   2. Hasil pengenalan gestur batu, gunting, dan kertas menggunakan metode klasik dan YOLO.  
   3. Hasil pengenalan kartu remi menggunakan metode klasik dan YOLO berdasarkan 52 kelas kartu utuh.  
   4. Tabel perbandingan *accuracy*, *macro F1-score*, dan waktu pemrosesan kedua metode pada data uji yang sama, serta visualisasi *confusion matrix* secara terpisah untuk masing-masing metode dan permasalahan. Gunakan 3 kelas untuk gestur batu, gunting, dan kertas serta 52 kelas untuk kartu remi.  
   5. Hasil evaluasi YOLO (mAP50 dan mAP50–95) pada data uji beranotasi *bounding box*. Jika bonus dikerjakan, dokumentasikan hasil *real-time* untuk kedua permasalahan beserta analisis kegagalan deteksi dan kesalahan klasifikasi.  
   6. Analisis cara kerja fungsi/program/algoritma dan hasilnya.  
6. Kesimpulan dari hasil implementasi dan pengujian.  
7. Daftar pustaka.  
8. Lampiran berisi:  
   1. Pranala repositori GitHub.  
   2. Pembagian tugas setiap anggota kelompok.