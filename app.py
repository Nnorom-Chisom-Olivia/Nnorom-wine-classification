import os
import joblib
import numpy as np
from flask import Flask, request, render_template

app = Flask(__name__)

# Load the saved model and scaler from the /model/ directory
model = joblib.load('model/wine_cultivar_model.pkl')
scaler = joblib.load('model/scaler.pkl')

# These must match the 6 features used in model_building.py
feature_names = ['alcohol', 'flavanoids', 'color_intensity', 'proline', 'od280/od315_of_diluted_wines', 'hue']

@app.route('/')
def home():
    return render_template('index.html', features=feature_names)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form
        input_data = [float(x) for x in request.form.values()]
        
        # Scale input using the loaded scaler
        final_features = scaler.transform([np.array(input_data)])
        
        # Prediction
        prediction = model.predict(final_features)
        
        # Map to requested names: Cultivar 1, 2, or 3
        cultivars = {0: "Cultivar 1", 1: "Cultivar 2", 2: "Cultivar 3"}
        output = cultivars[prediction[0]]

        return render_template('index.html', 
                               prediction_text=f'Predicted Origin: {output}',
                               features=feature_names)
    except Exception as e:
        return render_template('index.html', 
                               prediction_text='Error: Please check your inputs.',
                               features=feature_names)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)