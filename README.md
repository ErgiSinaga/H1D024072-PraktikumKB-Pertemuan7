H1D024072-PraktikumKB-Pertemuan7
Yustinus Ergi Owen Sinaga - Shift C

# Penjelasan Program 
Program ini adalah implementasi sederhana untuk mengenali spesies bunga Iris menggunakan neural network di TensorFlow/Keras. Program ini memuat data, melatih model klasifikasi, menampilkan hasil evaluasi, dan menerima input data baru untuk melakukan prediksi.

# 1.Import library
- `tensorflow`dan `keras`: untuk membuat dan melatih model neural network.
- `pandas`, `numpy`: untuk memproses data dan operasi numerik.
- `LabelEncoder`: mengubah label teks menjadi angka.
- `train_test_split`: memisahkan data menjadi set pelatihan dan pengujian.
- `confusion_matrix`: menilai performa prediksi secara detail.
- `matplotlib.pyplot`dan `seaborn`: untuk memvisualisasikan hasil pelatihan dan evaluasi.

# 2.Memuat dataset
- Membaca file `iris.data` lokal.
- Dataset memiliki 4 fitur: sepal length, sepal width, petal length, petal width.
- Label target adalah nama spesies Iris: `Iris-setosa`, `Iris-versicolor`, `Iris-virginica`.

# 3.Menyiapkan fitur dan label
- `X` berisi semua kolom fitur kecuali kolom terakhir.
- `y` berisi kolom label terakhir.
- Label diubah dari teks ke angka `0`, `1`, `2` menggunakan `LabelEncoder`.

# 4.Membagi data
- Data dibagi menjadi data latih (80%) dan data uji (20%).
- `random_state=42` memastikan pembagian data konsisten setiap kali dijalankan.

# 5.Membuat model neural network
Model dibuat menggunakan `Sequential` dengan struktur:
- Input layer sesuai 4 fitur.
- Dense layer ukuran 1000, 500, 300 dengan aktivasi `relu`.
- Output layer ukuran 3 dengan aktivasi `softmax` untuk klasifikasi tiga kelas.

# 6.Kompilasi model
- Optimizer: `adam`.
- Loss function: `sparse_categorical_crossentropy` karena label berformat angka tunggal.
- Metrics: `accuracy`.

# 7.Pelatihan model
- Dilakukan selama 50 epoch.
- `batch_size=32`.
- Validasi menggunakan data uji untuk melihat performa selama pelatihan.

# 8.Evaluasi model
- Menghitung `loss` dan `accuracy` pada data uji.
- Menampilkan hasil evaluasi ke layar.

# 9.Visualisasi hasil
- Menampilkan grafik `loss` dan `accuracy` dari history pelatihan.
- Membuat confusion matrix untuk membandingkan prediksi dengan label sebenarnya.

# 10.Prediksi data baru
- Fungsi `predict_new_data()` meminta input nilai fitur baru.
- Model memprediksi kelas spesies Iris yang cocok.
- Hasil prediksi dikembalikan ke bentuk label asli dan ditampilkan.

# Cara Menjalankan
1. Pastikan file `iris.data` berada di folder yang sama dengan `main.py`.
2. Jalankan program dengan perintah:
   ```bash
   python main.py
   ```
3. Program akan menampilkan ringkasan model, grafik evaluasi, confusion matrix, dan meminta input data baru untuk prediksi.