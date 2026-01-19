import numpy as np
import pandas as pd
from flask import Flask, request, render_template
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# 1. Prepare Data and Model
data = load_wine()
X = data.data
y = data.target
feature_names = data.feature_names

# Scale data and train model
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = LogisticRegression(max_iter=1000)
model.fit(X_scaled, y)

@app.route('/')
def home():
    return render_template('index.html', features=feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    # Get values from the form
    input_features = [float(x) for x in request.form.values()]
    final_features = scaler.transform([np.array(input_features)])
    
    prediction = model.predict(final_features)
    output = data.target_names[prediction[0]]

    return render_template('index.html', 
                           prediction_text=f'Predicted Wine Cultivar: {output.upper()}',
                           features=feature_names)

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)