# Car Price Prediction

## Repository Outline
1. README.md - Penjelasan gambaran umum project
2. P0M1_Muhammad_Dicky.ipynb - Notebook yang berisi pengolahan data dengan python
3. P0M1_Muhammad_Dicky_dataset.csv - Dataset yang berisi data mobil dan spesifikasinya
4. P0M1_Muhammad_Dicky_conceptual.txt - Text yang berisi jawaban soal conceptual problems
5. P0M1_Muhammad_Dicky_inf.ipynb - Notebook yang berisi pengujian model 

## Problem Background
Harga mobil dipengaruhi oleh banyak faktor: merek, tahun produksi, kategori kendaraan (SUV, sedan, hatchback), bahan bakar, jarak tempuh, kondisi mesin, dan fitur tambahan. Variasi harga antar model dan kategori sangat besar, meskipun spesifikasi teknis terlihat mirip.
Dengan memanfaatkan data historis harga mobil, perusahaan atau marketplace otomotif dapat membangun model machine learning untuk memprediksi harga yang adil dan kompetitif. Jika prediksi ini akurat, sistem dapat:
- Membantu penjual menentukan harga optimal agar lebih cepat laku.
- Membantu pembeli menilai kewajaran harga.
- Meningkatkan transparansi dan kepercayaan di pasar mobil bekas.
- Memberikan insight tren harga untuk strategi bisnis dan promosi.


## Project Output
1. Model Machine Learning untuk memprediksi harga mobil.
2. Exploratory Data Analysis (EDA) dari dataset dan insightnya.
3. Dashboard Streamlit 
4. Deployment di Hugging Face - https://huggingface.co/spaces/mdickyk/milestone2

## Data
Data : https://www.kaggle.com/datasets/deepcontractor/car-price-prediction-challenge/data

Jumlah data: 19.237 baris, 18 kolom.

| Kolom           | Deskripsi |
|-----------------|-----------|
| ID              | Identifikasi unik untuk setiap mobil dalam dataset. |
| Price           | Harga mobil. |
| Prod. year      | Tahun produksi mobil, semakin baru biasanya semakin mahal. |
| Cylinders       | Jumlah silinder mesin mobil. |
| Airbags         | Jumlah airbags yang tersedia di mobil. |
| Levy            | Pajak/biaya tambahan. |
| Manufacturer    | Nama pabrikan mobil. |
| Model           | Model spesifik dari mobil. |
| Category        | Jenis/kategori kendaraan. |
| Leather interior| Apakah mobil memiliki interior kulit. (Yes/No) |
| Fuel type       | Jenis bahan bakar. |
| Engine volume   | Kapasitas mesin, termasuk kemungkinan tanda 'Turbo'. |
| Mileage         | Jarak tempuh mobil, biasanya dalam km. |
| Gear box type   | Jenis transmisi. |
| Drive wheels    | Jenis penggerak roda. |
| Doors           | Jumlah pintu. |
| Wheel           | Posisi setir. (Left-hand, Right-hand) |
| Color           | Warna mobil. |

## Method
1. Data Preparation 
- Data Cleaning
- Handling missing values -> imputasi menggunakan median untuk numerik dan modus untuk kategorikal
- Outlier Handling -> Menggunakan Winsorizer 
- Feature engineering -> encoding menggunakan OneHotEncoder dan normalisasi numerik dengan RobustScaler

2. Modeling
- Supervised Learning -> Regression
- Model utama menggunakan K-Nearest Regressor dibandingkan dengan Random Forest, SVR, GradientBoostingregressor, dan DecisionTree
- Hyperparameter Tuning -> menggunakan RandomizedSearchCV

3. Evaluation 
- Menggunakan metrik evaluasi Root Mean Squarred Error (RMSE) dan dilakukan Cross Validation

4. Deployment
- Model terbaik disimpan ke .pkl 
- Deploy ke Hugging Face


## Stacks
Package yang digunakan :
1. Pandas
2. Numpy
3. Matplotlib
4. Seaborn
5. Scikit-Learn
6. Scipy
7. Pickle
8. Streamlit
9. Plotly


## Reference
Dataset : https://www.kaggle.com/datasets/deepcontractor/car-price-prediction-challenge/data 
Model : https://drive.google.com/drive/folders/1ZNAa8rbDm-cP0egS1Xw7WqDXvnV8foi7?usp=sharing
Model Deploy : https://huggingface.co/spaces/mdickyk/milestone2

---
