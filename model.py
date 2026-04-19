import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load data
data = pd.read_csv("house_price.csv")

X = data[['luas', 'kamar', 'umur']]
y = data['harga']

# Training model
model = LinearRegression()
model.fit(X, y)

# Simpan model
pickle.dump(model, open("model.pkl", "wb"))

print("Model berhasil dibuat!")