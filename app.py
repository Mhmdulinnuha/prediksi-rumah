from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    luas = float(request.form['luas'])
    kamar = float(request.form['kamar'])
    umur = float(request.form['umur'])

    data = np.array([[luas, kamar, umur]])
    hasil = model.predict(data)[0]

    return render_template("index.html", prediksi=round(hasil,2))

if __name__ == '__main__':
    app.run(debug=True)