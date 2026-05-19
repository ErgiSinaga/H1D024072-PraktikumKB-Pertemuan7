# 1. Import library yang diperlukan
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix # Tambahan untuk evaluasi matriks
import matplotlib.pyplot as plt # Tambahan untuk visualisasi
import seaborn as sns # Tambahan untuk visualisasi

# Menggunakan file 'iris.data' lokal yang sudah kamu miliki
dataset = pd.read_csv('iris.data', header=None, sep=',')

# Menyusun data X (fitur) dan y (label)
X = dataset.iloc[:, :-1].values 
y = dataset.iloc[:, -1].values 

# Mengonversi label dari string menjadi bentuk numerik (0, 1, 2)
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y) 

# Memisahkan dataset menjadi data latih (80%) dan data uji (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Membuat model dengan 1 layer input dan 4 layer Dense (1000, 500, 300, 3)
model = Sequential([
    Input(shape=X_train.shape[1:]),
    Dense(1000, activation='relu'),
    Dense(500, activation='relu'),
    Dense(300, activation='relu'),
    Dense(3, activation='softmax')
])

# Melihat summary dari arsitektur model
model.summary()

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy', # Menggunakan sparse karena label berbentuk numerik tunggal
    metrics=['accuracy']
)

# Proses belajar dari data untuk meminimalkan fungsi loss
history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test)
)

# Menilai kinerja loss dan accuracy setelah dilatih
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Loss: {loss}, Accuracy: {accuracy}")

# Memvisualisasikan perubahan loss dan accuracy dari epoch ke epoch
pd.DataFrame(history.history).plot(figsize=(10,6))
plt.title('Grafik Loss dan Accuracy')
plt.show()

predictions = model.predict(X_test)
predicted_classes = predictions.argmax(axis=1) # Mengambil nilai probabilitas tertinggi

print("Prediksi:", predicted_classes)
print("Label Asli:", y_test)

# Menampilkan perbandingan prediksi dan label asli
cm = confusion_matrix(y_test, predicted_classes)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

def predict_new_data():
    print("\n--- Masukkan Data Baru ---")
    sepal_length = float(input("Masukkan sepal length: "))
    sepal_width = float(input("Masukkan sepal width: "))
    petal_length = float(input("Masukkan petal length: "))
    petal_width = float(input("Masukkan petal width: "))

    # Membuat data array baru
    new_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    # Melakukan prediksi
    prediction = model.predict(new_data)
    predicted_class = prediction.argmax(axis=1)
    
    # Mengonversi kembali hasil prediksi menjadi nama spesies bunga
    predicted_label = label_encoder.inverse_transform(predicted_class)
    print(f"Prediksi kelas: {predicted_label[0]}")

predict_new_data()