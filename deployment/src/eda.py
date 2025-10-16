#import
import streamlit as st
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from PIL import Image

def run():
    # Judul
    st.title('Car Price Prediction')

    # Load Gambar
    gambar_header = Image.open('src/car.jpg')
    st.image(gambar_header)

    st.write('## Latar Belakang')
    st.write('''Harga mobil dipengaruhi oleh banyak faktor: merek, tahun produksi, kategori kendaraan (SUV, sedan, hatchback), bahan bakar, jarak tempuh, kondisi mesin, dan fitur tambahan. Variasi harga antar model dan kategori sangat besar, meskipun spesifikasi teknis terlihat mirip.
    Dengan memanfaatkan data historis harga mobil, perusahaan atau marketplace otomotif dapat membangun model machine learning untuk memprediksi harga yang adil dan kompetitif. Jika prediksi ini akurat, sistem dapat:

- Membantu penjual menentukan harga optimal agar lebih cepat laku.


- Membantu pembeli menilai kewajaran harga.


- Meningkatkan transparansi dan kepercayaan di pasar mobil bekas.


- Memberikan insight tren harga untuk strategi bisnis dan promosi.
''')
    
    # Menampilkan dataset
    st.write('# Dataset')
    st.write(''' 
             Dataset diambil dari web [Kaggle] : https://www.kaggle.com/datasets/deepcontractor/car-price-prediction-challenge/data
             ''')
    
    # load dataset
    df = pd.read_csv('src/P1M2_Muhammad_Dicky_dataset.csv')
    
    # Data cleaning untuk visualisasi

    # Rename kolom menjadi lebih rapi
    df = df.rename(columns={
    "Prod. year": "year",
    "Cylinders": "cylinders",
    "Airbags": "airbags",
    "Levy": "levy",
    "Manufacturer": "manufacturer",
    "Model": "model",
    "Category": "category",
    "Leather interior": "leather_interior",
    "Fuel type": "fuel_type",
    "Engine volume": "engine_volume",
    "Mileage": "mileage",
    "Gear box type": "gearbox_type",
    "Drive wheels": "drive_wheels",
    "Doors": "doors",
    "Wheel": "wheel",
    "Color": "color",
    "Price": "price",
    "ID": "id"
})
    # Drop kolom id
    df = df.drop(columns=["id"])

    # Ganti "-" jadi NaN, ubah ke int
    df["levy"] = df["levy"].replace("-", np.nan).astype("Int64")
    # Hapus " km" & koma, jadikan int
    df["mileage"] = (
    df["mileage"]
    .str.replace(" km","", regex=False)
    .str.replace(",","", regex=False)
    .astype(int)
)
    # Buat kolom is_turbo (0=tidak turbo, 1=turbo)
    df["is_turbo"] = df["engine_volume"].str.contains("Turbo", case=False, na=False).astype(int)

    # Bersihkan teks " Turbo" lalu ubah jadi float
    df["engine_volume"] = (
    df["engine_volume"]
    .str.replace(" Turbo","", regex=False)
    .astype(float)
)
    # Rapikan data doors
    df["doors"] = (df["doors"].astype("string").str.strip().replace({"04-May": "4-5", "02-Mar": "2-3", ">5": "5+"}))

    # Leather interior: Yes/No → 1/0
    df["leather_interior"] = df["leather_interior"].map({"Yes":1, "No":0}).astype("Int64")

    # Ambil kata pertama (Left / Right) supaya konsisten
    df["wheel"] = df["wheel"].str.strip().str.split().str[0]
    df["wheel"] = df["wheel"].replace({"Right-hand": "Right"})

    # Drop rows yang price nya >= 600000 
    df['price'] = pd.to_numeric(df['price'], errors="coerce")
    df = df[df['price'] < 600000]
    st.dataframe(df)

    # Visualisasi
    st.write('# Exploratory Data Analysis')

    # 1. Distribusi Variabel Price
    st.write('## 1. Distribusi Variabel Price')

    fig = plt.figure(figsize=(8,5))
    sns.histplot(df["price"], bins=100, kde=True)
    plt.title("Distribusi Harga Mobil (price)")
    plt.xlabel("price")
    plt.ylabel("Frekuensi")
    st.pyplot(fig)

    st.write('**Insight :** ')
    st.write(''' 
- Distribusi harga mobil condong ke kanan (right-skewed). Artinya, mayoritas mobil dijual pada rentang harga rendah hingga menengah.

- Hanya sedikit mobil yang memiliki harga sangat tinggi, namun nilai ekstrim tersebut membuat distribusi menjadi tidak seimbang.

- Kondisi ini berpotensi memengaruhi model prediksi karena outlier bisa menarik rata-rata dan membuat model bias.''')

    # 2. Perbandingan Median Harga per Jenis Bahan Bakar
    st.write('## 2. Perbandingan Median Harga per Jenis Bahan Bakar')

    top = df["fuel_type"].value_counts().head(6).index
    med_fuel = (df[df["fuel_type"].isin(top)]
              .groupby("fuel_type")["price"].median()
              .sort_values(ascending=False))

    fig = plt.figure(figsize=(10,6))
    ax = med_fuel.plot(kind="bar")

    plt.title("Perbandingan Median Harga per Jenis Bahan Bakar (Top 6)")
    plt.xlabel("Fuel Type")
    plt.ylabel("Median Harga")
    plt.xticks(rotation=25, ha="right")

    for container in ax.containers:
        ax.bar_label(container, fmt="%.0f", padding=3)

    plt.tight_layout()
    st.pyplot(fig)
    
    st.write('**Insight :**')
    st.write('''
- Plug-in Hybrid memiliki median harga tertinggi, wajar karena termasuk teknologi baru yang lebih efisien dan ramah lingkungan.

- Diesel juga menunjukkan median harga tinggi, bukan karena teknologi baru, melainkan karena umumnya digunakan pada kendaraan besar atau premium (SUV, pick-up, truk ringan) yang harganya relatif mahal.

- CNG memiliki median harga terendah, menandakan kendaraan dengan bahan bakar ini lebih ekonomis dan ditujukan untuk segmen harga rendah.

- Petrol, Hybrid, dan LPG berada di posisi menengah, mencerminkan segmen pasar yang lebih luas dengan variasi harga.

- Temuan ini masuk akal secara bisnis: teknologi yang lebih baru/efisien atau segmen premium cenderung punya harga lebih tinggi.''')
    
    # 3. Perbandingan Median Harga per Manufacturer
    st.write('## 3. Perbandingan Median Harga per Manufacturer')

    rank = (df.groupby("manufacturer")["price"]
          .agg(count="count", median="median")
          .query("count >= 50")
          .sort_values("median", ascending=False)
          .head(15))
    fig = plt.figure(figsize=(10,5))
    rank["median"].sort_values().plot(kind="barh")
    plt.title("Perbandingan Median Harga per Manufacturer")
    plt.xlabel("Median Harga"); plt.ylabel("Manufacturer")
    plt.tight_layout()
    st.pyplot(fig)

    st.write('**Insight :** ')
    st.write('''
- Perbedaan median harga antar-merek cukup signifikan. Terlihat adanya gap antara merek dengan harga tinggi dan merek dengan harga lebih terjangkau.

- Merek premium seperti Porsche dan BMW konsisten berada di kelompok atas, sesuai citra brand yang berfokus pada segmen luxury.

- Merek mass-market/volume seperti Suzuki, Mitsubishi, Honda cenderung memiliki median harga lebih rendah, menargetkan pasar yang lebih luas dan ekonomis.

- SsangYong muncul dengan median harga tertinggi dalam data, yang menarik karena secara umum merek ini tidak selalu diasosiasikan sebagai brand premium. Hal ini bisa jadi dipengaruhi oleh distribusi data dalam dataset (misalnya lebih banyak model SUV/khusus yang tercatat).''')

    # 4. Hubungan Kategori Mobil dengan Harga
    st.write('## 4. Hubungan Kategori Mobil dengan Harga')

    fig = plt.figure(figsize=(12,6))
    ax = sns.barplot(
        data=df, 
        x="category", 
        y="price", 
        estimator=np.median, 
        errorbar=None,
        order=df.groupby("category")["price"].median().sort_values(ascending=False).index
)
    plt.xticks(rotation=45)
    plt.title("Median Harga Mobil per Kategori")
    ax.bar_label(ax.containers[0], fmt="%.0f")
    st.pyplot(fig)

    st.write('**Insight :**')
    st.write('''- Pickup memiliki median harga tertinggi dibanding kategori lain, menandakan kendaraan ini umumnya lebih mahal.

- Jeep juga tergolong kategori dengan median harga tinggi.

- Goods wagon dan Limousine justru memiliki median harga relatif rendah.

- Kendaraan berukuran besar atau untuk kebutuhan khusus (Pickup, Jeep, Minivan) cenderung lebih mahal dibanding kendaraan kompak seperti Hatchback atau Sedan.''')


    # 5. Heatmap Korelasi Numerik
    st.write('## 5. Heatmap Korelasi Numerik')

    fig = plt.figure(figsize=(8,6))
    sns.heatmap(df[["price","year","cylinders","airbags","mileage"]].corr(),
            annot=True, cmap="coolwarm")
    plt.title("Korelasi Variabel Numerik")
    st.pyplot(fig)

    st.write('**Insight :**')
    st.write('''- Harga naik seiring tahun produksi lebih baru.

- Variabel lain (cylinders, airbags, mileage) punya korelasi sangat lemah terhadap harga.

- Mobil baru cenderung memiliki lebih banyak airbags.

- Tidak ada multikolinearitas kuat antar variabel numerik. ''')
    
    # 6. Hubungan Year dengan Price
    st.write('## 6. Hubungan Year dengan Price')

    fig = plt.figure(figsize=(7,4))
    plt.scatter(df["year"], df["price"], s=8, alpha=0.25)
    plt.title("Year vs Price"); plt.xlabel("year"); plt.ylabel("price")
    plt.tight_layout()
    st.plotly_chart(fig)

    st.write('**Insight :**')
    st.write('''- Tren positif: Semakin baru tahun produksi, harga mobil cenderung lebih tinggi.

- Sebaran makin lebar pada tahun-tahun baru.

- Tahun lama jumlah datanya sedikit, sehingga titik terlihat jarang; beberapa nilai tinggi/aneh bisa karena kolektor/antik. ''')

if __name__ == '__main__':
    run()