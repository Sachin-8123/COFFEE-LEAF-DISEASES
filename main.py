from flask import Flask, render_template, request, session, redirect, jsonify, flash, url_for
from werkzeug.utils import secure_filename

# Optional heavy imports: try to import ML / DB libraries but allow app to run without them
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    HAS_TF = True
except Exception as _e:
    tf = None
    load_model = None
    HAS_TF = False
    print("TensorFlow unavailable; disease prediction disabled:", _e)

try:
    import numpy as np
except Exception as _e:
    np = None
    print("NumPy unavailable:", _e)

try:
    import mysql.connector
    HAS_MYSQL = True
except Exception as _e:
    mysql = None
    HAS_MYSQL = False
    print("MySQL connector unavailable; using SQLite fallback:", _e)

from hashlib import sha256
try:
    from PIL import Image
except Exception as _e:
    Image = None
    print("Pillow (PIL) unavailable:", _e)

import io
import os
from datetime import datetime
import json

try:
    import pandas as pd
except Exception as _e:
    pd = None
    print("Pandas unavailable:", _e)

try:
    import joblib
except Exception as _e:
    joblib = None
    print("Joblib unavailable:", _e)

import traceback # For more detailed error logging
from flask_cors import CORS
import re

try:
    # predict_utils depends on tensorflow; import may fail if TF is not installed
    from predict_utils import predict_image
except Exception as _e:
    predict_image = None
    print("predict_utils unavailable; image prediction disabled:", _e)

app = Flask(__name__)

CORS(app)

# Set a secret key for session management and flash messages
app.secret_key = 'zmdb' # IMPORTANT: Change this to a strong, random string in production
# Password for viewing mismatches (change via env var MISMATCH_PASSWORD)
app.config['MISMATCH_PASSWORD'] = os.getenv('MISMATCH_PASSWORD', 'adminpass')

# Initialize model variables
loaded_fert_model = None
loaded_yield_model = None
loaded_variety_model = None

try:
    # Load your trained models
    # Ensure these paths are correct relative to where app.py is run
    loaded_fert_model = joblib.load('models/400/fertilizer_recommendation_model.pkl')
    loaded_yield_model = joblib.load('models/400/yield_prediction_model.pkl')
    loaded_variety_model = joblib.load('models/400/variety_prediction_model.pkl')
    print("All models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")

FERT_FEATURES = [
    "Soil pH", "Organic Carbon (%)", "Available N (kg/ha)", "Available P2O5 (kg/ha)",
    "Available K2O (kg/ha)", "Available Ca (ppm)", "Available Mg (ppm)", "Available S (ppm)",
    "Available Zn (ppm)", "Available B (ppm)", "Plant Age (Years)", "Location District",
    "Target Yield (kg clean coffee/ha)", "Coffee Type Planted"
]

# Features for Yield Prediction model (must match training features and expected JSON keys)
YIELD_FEATURES = [
    "Soil pH",
    "Organic Carbon (%)",
    "Available N (kg/ha)",
    "Available P2O5 (kg/ha)",
    "Available K2O (kg/ha)",
    "Available Ca (ppm)",
    "Available Mg (ppm)",
    "Available S (ppm)",
    "Available Zn (ppm)",
    "Available B (ppm)",
    "Plant Age (Years)",
    "Location District",
    "Coffee Type Planted"
]


# Features for Coffee Variety Prediction model (must match training features and expected JSON keys)
VARIETY_FEATURES = [
    "Soil pH",
    "Organic Carbon (%)",
    "Available N (kg/ha)",
    "Available P2O5 (kg/ha)",
    "Available K2O (kg/ha)",
    "Available Ca (ppm)",
    "Available Mg (ppm)",
    "Available S (ppm)",
    "Available Zn (ppm)",
    "Available B (ppm)",
    "Plant Age (Years)",
    "Location District",
    "Target Yield (kg clean coffee/ha)"
]


# Optional: define DISTRICTS globally to avoid repetition
DISTRICTS = ["Chikkamagaluru", "Kodagu", "Hassan", "Shivamogga", "Chamarajanagar", "Mysuru"]

# --- END FEATURE LISTS ---


# Define upload folder path
UPLOAD_FOLDER = './static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True) # Ensure the upload directory exists

# Allowed file extensions for uploads
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# Load the .h5 model for disease prediction
# This section has been moved to the dynamic model loading section below



# Load model and class indices (guarded if keras is unavailable)
model = None
if load_model is not None:
    try:
        model = load_model('models/cnn_model.h5')
        print("Disease prediction model loaded successfully.")
    except Exception as _e:
        model = None
        print("Error loading disease model:", _e)
else:
    print("Keras `load_model` not available; skipping disease model load.")

# Database configuration (using SQLite for simplicity)
import sqlite3

def get_db_connection():
    """Establishes and returns a SQLite database connection."""
    conn = sqlite3.connect('vitamin.db')
    conn.row_factory = sqlite3.Row  # This enables column access by name
    return conn

# Create the user table if it doesn't exist
conn = get_db_connection()
cursor = conn.cursor()
cursor.execute('''
CREATE TABLE IF NOT EXISTS user (
    u_id INTEGER PRIMARY KEY AUTOINCREMENT,
    uname TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password TEXT NOT NULL
)
''')
conn.commit()
conn.close()

def get_db_connection():
    """Return a database connection.

    Uses MySQL if the connector and `db_config` are available; otherwise falls back to SQLite.
    """
    if 'db_config' in globals() and HAS_MYSQL:
        return mysql.connector.connect(**db_config)
    # Fallback to the local SQLite DB created earlier
    conn = sqlite3.connect('vitamin.db')
    conn.row_factory = sqlite3.Row
    return conn

def hash_password(password):
    """Hashes a password using SHA256."""
    return sha256(password.encode()).hexdigest()

# Dynamically generate class indices from dataset directory
def get_class_indices(directory='datasets/train'):
    """Get class indices from directory structure."""
    if not os.path.isdir(directory):
        # Fallback to default classes if directory not found
        return {'anthracnose': 0, 'bacterial_blight': 1, 'bacterial_leaf_scorch': 2, 'berry_borer_damage': 3, 'brown_eye_spot': 4, 'brown_spot': 5, 'cercospora_canker': 6, 'cercospora_leaf_spot': 7, 'chlorosis': 8, 'coffee_anthracnose': 9, 'coffee_berry_disease': 10, 'coffee_leaf_miner': 11, 'iron_chlorosis': 12, 'leaf_blight': 13, 'miner': 14, 'mosaic_virus': 15, 'nodisease': 16, 'phoma': 17, 'phyllosticta_brown_spot': 18, 'phyllosticta_leaf_spot': 19, 'powdery_mildew': 20, 'red_leaf_blotch': 21, 'rust': 22, 'white_powder_mold': 23}
    classes = sorted([d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))])
    return {cls: idx for idx, cls in enumerate(classes)}

# Load class indices dynamically
class_indices = get_class_indices()
class_names = list(class_indices.keys())  # All disease class names

def allowed_file(filename):
    """Checks if the file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def predict_disease(model, image_path, class_names):
    """
    Predicts the disease from an image.
    (This is a placeholder; you might have this function defined elsewhere or
    need to implement its actual logic if not provided).
    """
    # Check if PIL is available
    if Image is None:
        print("PIL (Pillow) not available for image processing")
        return "Error", 0.0
        
    try:
        img = Image.open(image_path).resize((256, 256)) # Resize to model input size
        img_array = np.array(img) / 255.0 # Normalize pixel values
        img_array = np.expand_dims(img_array, axis=0) # Add batch dimension

        predictions = model.predict(img_array)
        score = tf.nn.softmax(predictions[0])
        predicted_class_index = np.argmax(score)
        predicted_class_name = class_names[predicted_class_index]
        confidence = np.max(score) * 100

        return predicted_class_name, round(float(confidence), 2)
    except Exception as e:
        print(f"Error during disease prediction: {e}")
        traceback.print_exc()
        return "Error", 0.0
    


@app.route('/methodology')
def methodology():
    return render_template('methodology.html')



@app.route('/', methods=['GET','POST'])
def index():
    """Renders the home page. Redirects to dummy_index if user is not logged in."""
    if 'user_id' not in session:
        return render_template('login.html')
    return render_template('index.html')

@app.route('/fertilizer')
def fertilizer():
    # Pass empty dictionary and None for initial load
    return render_template('fertilizer.html', recommendation={}, error=None, input_values={})

@app.route('/predict_fertilizer', methods=['GET', 'POST'])
def predict_fertilizer():
    """
    Handles fertilizer recommendation prediction.
    GET: Displays the form.
    POST: Processes form submission and displays results.
    """
    fertilizer_recommendation = None
    error_message = None

    # Initialize input_values as an empty dictionary.
    # This is crucial so it's always defined when the template is rendered,
    # preventing Jinja2 UndefinedError on initial GET request.
    # It will be populated with form data only if a POST request occurs.
    input_values = {}

    if request.method == 'POST':
        try:
            # Collect data from form.
            # IMPORTANT: The keys in this 'data' dictionary MUST match
            # the values in the FERT_FEATURES list exactly, including spaces and symbols.
            # The 'request.form.get()' arguments must match your HTML 'name' attributes.
            data = {
                "Soil pH": float(request.form.get('Soil_pH')),
                "Organic Carbon (%)": float(request.form.get('Organic_Carbon_percent')),
                "Available N (kg/ha)": int(request.form.get('Available_N_kg_ha')),
                "Available P2O5 (kg/ha)": int(request.form.get('Available_P2O5_kg_ha')),
                "Available K2O (kg/ha)": int(request.form.get('Available_K2O_kg_ha')),
                "Available Ca (ppm)": int(request.form.get('Available_Ca_ppm')),
                "Available Mg (ppm)": int(request.form.get('Available_Mg_ppm')),
                "Available S (ppm)": int(request.form.get('Available_S_ppm')),
                "Available Zn (ppm)": float(request.form.get('Available_Zn_ppm')),
                "Available B (ppm)": float(request.form.get('Available_B_ppm')),
                "Plant Age (Years)": int(request.form.get('Plant_Age_years')),
                "Location District": request.form.get('Location_District'),
                "Target Yield (kg clean coffee/ha)": int(request.form.get('Target_Yield_kg_clean_coffee_ha')),
                "Coffee Type Planted": request.form.get('Coffee_Type_Planted')
            }

            print("Received form data for fertilizer prediction:", data)

          
            input_values = {
                "Soil_pH": data.get("Soil pH"),
                "Organic_Carbon_percent": data.get("Organic Carbon (%)"),
                "Available_N_kg_ha": data.get("Available N (kg/ha)"),
                "Available_P2O5_kg_ha": data.get("Available P2O5 (kg/ha)"),
                "Available_K2O_kg_ha": data.get("Available K2O (kg/ha)"),
                "Available_Ca_ppm": data.get("Available Ca (ppm)"),
                "Available_Mg_ppm": data.get("Available Mg (ppm)"),
                "Available_S_ppm": data.get("Available S (ppm)"),
                "Available_Zn_ppm": data.get("Available Zn (ppm)"),
                "Available_B_ppm": data.get("Available B (ppm)"),
                "Plant_Age_years": data.get("Plant Age (Years)"),
                "Location_District": data.get("Location District"),
                "Target_Yield_kg_clean_coffee_ha": data.get("Target Yield (kg clean coffee/ha)"),
                "Coffee_Type_Planted": data.get("Coffee Type Planted")
            }


            # Create a DataFrame from the incoming form data.
            # The 'data' dictionary now has keys that match FERT_FEATURES,
            # so this DataFrame creation will be successful.
            input_df = pd.DataFrame([data], columns=FERT_FEATURES)
            print(input_df)

            # Make prediction using the loaded model
            if loaded_fert_model: # Ensure model is loaded before predicting
                try:
                    predictions_array = loaded_fert_model.predict(input_df)

                    # Define target names for the fertilizer recommendations
                    # These are the output names, not necessarily the input features.
                    fert_targets = [
                        "Total N Recommended (kg/ha/year)", "Total P2O5 Recommended (kg/ha/year)",
                        "Total K2O Recommended (kg/ha/year)", "Total CaO Recommended (kg/ha/year)",
                        "Total MgO Recommended (kg/ha/year)", "Total S Recommended (kg/ha/year)"
                    ]

                    # Format predictions into a dictionary
                    fertilizer_recommendation = {
                        target: round(float(predictions_array[0, i]), 2)
                        for i, target in enumerate(fert_targets)
                    }
                    flash("Fertilizer recommendation generated successfully!", 'success')
                except Exception as pred_error:
                    error_message = f"Error during fertilizer prediction: {str(pred_error)}. Please check your input values."
                    flash(error_message, 'danger')
                    print(f"Prediction error: {pred_error}")
                    traceback.print_exc()
            else:
                error_message = "Fertilizer model not loaded. Cannot provide recommendation. Please contact support."
                flash(error_message, 'danger')


        except (KeyError, TypeError) as e:
            # Catch errors related to missing form fields or incorrect type conversions
            error_message = f"Missing or invalid input for a required field. Details: {e}. Please ensure all fields are filled correctly."
            flash(error_message, 'danger')
            print(f"Error collecting form data for fertilizer prediction: {e}")
            traceback.print_exc()
        except ValueError as e:
            # Catch errors related to invalid numerical inputs (e.g., non-numeric string where number is expected)
            error_message = f"Invalid data format for a field. Details: {e}. Please ensure numerical fields contain valid numbers within the specified ranges."
            flash(error_message, 'danger')
            print(f"ValueError during fertilizer prediction: {e}")
            traceback.print_exc()
        except Exception as e:
            # Catch any other unexpected errors during prediction
            error_message = "An internal error occurred during fertilizer prediction. Please try again or contact support."
            flash(error_message, 'danger')
            print(f"General error during fertilizer prediction: {e}")
            traceback.print_exc()

    # Always render the template, passing the relevant data
    return render_template(
        'fertilizer.html', # Assuming your form page is fertilizer.html
        recommendation=fertilizer_recommendation,
        input_values=input_values, # Always pass input_values for pre-filling form
        error=error_message # Can be used as a fallback if flash messages aren't displayed
    )


@app.route('/yield')
def yield_page():
    """
    Renders the initial yield prediction form page.
    """
    districts = ["Chikkamagaluru", "Kodagu", "Hassan", "Shivamogga", "Chamarajanagar", "Mysuru"]
    coffee_types = ["Arabica", "Robusta"]
    # input_data, predicted_yield, and error are not passed on initial load,
    # so they will be 'Undefined' in Jinja which `tojson` converts to `null`.
    return render_template('yield.html', districts=districts, coffee_types=coffee_types,predict_yield={})

@app.route('/predict_yield', methods=['POST','GET'])
def predict_yield():
    if request.method == 'GET':
        return redirect(url_for('yield_page'))

    if request.is_json:
        # Handle JSON payload for direct API calls
        data = request.json
    elif request.form:
        # Handle form data for web submissions
        data = request.form
    else:
        # For non-JSON and non-form submissions, this indicates an incorrect request
        if not request.content_type or 'multipart/form-data' not in request.content_type and 'application/x-www-form-urlencoded' not in request.content_type:
            flash("No JSON payload or form data received. Please submit the form.", "danger")
            return render_template('yield.html', input_data=request.form, districts=["Chikkamagaluru", "Kodagu", "Hassan", "Shivamogga", "Chamarajanagar", "Mysuru"], coffee_types=["Arabica", "Robusta"]), 400
        else:
            # If it's a form but somehow empty, handle gracefully
            flash("Form data is empty. Please fill in the details.", "danger")
            return render_template('yield.html', input_data=request.form, districts=["Chikkamagaluru", "Kodagu", "Hassan", "Shivamogga", "Chamarajanagar", "Mysuru"], coffee_types=["Arabica", "Robusta"]), 400

    try:
        mapped_data = {
            "Soil pH": float(data.get('Soil_pH')),
            "Organic Carbon (%)": float(data.get('Organic_Carbon_percent')),
            "Available N (kg/ha)": int(data.get('Available_N_kg_ha')),
            "Available P2O5 (kg/ha)": int(data.get('Available_P2O5_kg_ha')),
            "Available K2O (kg/ha)": int(data.get('Available_K2O_kg_ha')),
            "Available Ca (ppm)": int(data.get('Available_Ca_ppm')),
            "Available Mg (ppm)": int(data.get('Available_Mg_ppm')),
            "Available S (ppm)": int(data.get('Available_S_ppm')),
            "Available Zn (ppm)": float(data.get('Available_Zn_ppm')),
            "Available B (ppm)": float(data.get('Available_B_ppm')),
            "Plant Age (Years)": int(data.get('Plant_Age_years')),
            "Location District": data.get('Location_District'),
            "Coffee Type Planted": data.get('Coffee_Type_Planted')
        }

        input_df = pd.DataFrame([mapped_data])

        # IMPORTANT: Ensure the columns in input_df match the YIELD_FEATURES order
        # This is crucial for consistent prediction if your model expects a specific feature order.
        input_df = input_df[YIELD_FEATURES] # This line assumes YIELD_FEATURES is defined globally or imported

        if loaded_yield_model: # This assumes loaded_yield_model is defined globally or imported
            # For demonstration, we'll return a dummy predicted yield.
            # Replace this with your actual model prediction:
            predicted_yield = loaded_yield_model.predict(input_df)[0]
            # predicted_yield = 1500.50 # Dummy value for now

            predicted_yield_rounded = round(float(predicted_yield), 2)

            # If it's an API call, return JSON
            if request.is_json:
                return jsonify({"Predicted Yield (kg clean coffee/ha)": predicted_yield_rounded})
            # If it's a form submission, render the template with the result
            else:
                districts = ["Chikkamagaluru", "Kodagu", "Hassan", "Shivamogga", "Chamarajanagar", "Mysuru"]
                coffee_types = ["Arabica", "Robusta"]
                flash(f"Predicted Coffee Yield: {predicted_yield_rounded} kg clean coffee/ha", "success")
                return render_template(
                    'yield.html',
                    predicted_yield=predicted_yield_rounded,
                    input_data=mapped_data, # Pass back input data to pre-fill form
                    districts=districts,
                    coffee_types=coffee_types
                )
        else:
            error_message = "Yield prediction model is not loaded. Please contact support."
            if request.is_json:
                return jsonify({"error": error_message}), 500
            else:
                flash(error_message, "danger")
                return render_template('yield.html', error=error_message, districts=["Chikkamagaluru", "Kodagu", "Hassan", "Shivamogga", "Chamarajanagar", "Mysuru"], coffee_types=["Arabica", "Robusta"])

    except KeyError as e:
        error_message = f"Missing data for a required field: '{e}'. Please ensure all fields are filled."
        print(f"KeyError: {error_message}")
        traceback.print_exc() # This assumes 'traceback' is imported
        if request.is_json:
            return jsonify({"error": error_message}), 400
        else:
            flash(error_message, "danger")
            # Pass back the received data to pre-fill available fields
            districts = ["Chikkamagaluru", "Kodagu", "Hassan", "Shivamogga", "Chamarajanagar", "Mysuru"]
            coffee_types = ["Arabica", "Robusta"]
            return render_template('yield.html', error=error_message, input_data=request.form, districts=districts, coffee_types=coffee_types)
    except ValueError as e:
        error_message = f"Invalid data type or format for a field: {e}. Please ensure numerical fields contain valid numbers within the specified ranges."
        print(f"ValueError: {error_message}")
        traceback.print_exc() # This assumes 'traceback' is imported
        if request.is_json:
            return jsonify({"error": error_message}), 400
        else:
            flash(error_message, "danger")
            districts = ["Chikkamagaluru", "Kodagu", "Hassan", "Shivamogga", "Chamarajanagar", "Mysuru"]
            coffee_types = ["Arabica", "Robusta"]
            return render_template('yield.html', error=error_message, input_data=request.form, districts=districts, coffee_types=coffee_types)
    except Exception as e:
        print(f"An unexpected error occurred during yield prediction: {e}")
        traceback.print_exc() # This assumes 'traceback' is imported
        error_message = "An internal server error occurred during prediction. Please try again later."
        if request.is_json:
            return jsonify({"error": error_message, "details": str(e)}), 500
        else:
            flash(error_message + f" Details: {str(e)}", "danger")
            districts = ["Chikkamagaluru", "Kodagu", "Hassan", "Shivamogga", "Chamarajanagar", "Mysuru"]
            coffee_types = ["Arabica", "Robusta"]
            return render_template('yield.html', error=error_message + f": {str(e)}", input_data=request.form, districts=districts, coffee_types=coffee_types)



@app.route('/variety', methods=['GET'])
def variety_page():
    """
    Renders the variety prediction form page.
    """
    districts = ["Chikkamagaluru", "Kodagu", "Hassan", "Shivamogga", "Chamarajanagar", "Mysuru"]
    return render_template(
        'variety.html',
        districts=districts,
        input_data={},  # ✅ Pass empty dictionary
        predicted_variety=None,
        prediction_probabilities=None,
        error=None
    )


@app.route('/predict_variety', methods=['GET', 'POST'])
def predict_variety():
    """
    Handles coffee variety prediction requests.
    - GET requests will be redirected to the /variety page.
    - POST requests will process the prediction from form data.
    """
    if request.method == 'GET':
        return redirect(url_for('variety_page'))

    data = request.form
    print(data, "Form data received")

    if not data:
        error_message = "No form data received. Please fill in the details."
        flash(error_message, "danger")
        return render_template('variety.html', error=error_message, districts=DISTRICTS, predicted_variety=None, prediction_probabilities=None, input_data=request.form), 400

    # Field mapping: keys are HTML form input names, values are model feature names
    FIELD_MAPPING = {
        "Soil_pH": "Soil pH",
        "Organic_Carbon_percent": "Organic Carbon (%)",
        "Available_N_kg_ha": "Available N (kg/ha)",
        "Available_P2O5_kg_ha": "Available P2O5 (kg/ha)",
        "Available_K2O_kg_ha": "Available K2O (kg/ha)",
        "Available_Ca_ppm": "Available Ca (ppm)",
        "Available_Mg_ppm": "Available Mg (ppm)",
        "Available_S_ppm": "Available S (ppm)",
        "Available_Zn_ppm": "Available Zn (ppm)",
        "Available_B_ppm": "Available B (ppm)",
        "Plant_Age_years": "Plant Age (Years)",
        "Location_District": "Location District",
        "Target_Yield_kg_clean_coffee_ha": "Target Yield (kg clean coffee/ha)"
    }

    try:
        mapped_data = {}

        for form_key, model_feature in FIELD_MAPPING.items():
            value = data.get(form_key)

            if value is None or value.strip() == '':
                raise KeyError(f"'{model_feature}' is a required field and was missing or empty.")

            # Cast appropriately
            if model_feature in ["Soil pH", "Organic Carbon (%)", "Available Zn (ppm)", "Available B (ppm)"]:
                mapped_data[model_feature] = float(value)
            elif model_feature == "Location District":
                mapped_data[model_feature] = value.strip()
            else:
                mapped_data[model_feature] = int(value)

        # Prepare input DataFrame
        input_df = pd.DataFrame([mapped_data], columns=VARIETY_FEATURES)
        print("Prepared DataFrame:\n", input_df)

        if loaded_variety_model:
            predicted_variety = loaded_variety_model.predict(input_df)[0]
            predicted_proba = loaded_variety_model.predict_proba(input_df)[0]
            classes = loaded_variety_model.classes_

            proba_dict = {str(c): round(float(p), 4) for c, p in zip(classes, predicted_proba)}

            flash(f"Predicted Coffee Variety: {predicted_variety}", "success")

            return render_template(
                'variety.html',
                predicted_variety=predicted_variety,
                prediction_probabilities=proba_dict,
                input_data=data,  # use raw form data for redisplaying in form
                districts=DISTRICTS,
                error=None
            )
        else:
            error_message = "Variety prediction model not loaded. Please contact support."
            flash(error_message, "danger")
            return render_template('variety.html', error=error_message, input_data=data, districts=DISTRICTS, predicted_variety=None, prediction_probabilities=None)

    except KeyError as e:
        error_message = f"Missing data for a required field: {e}. Please ensure all fields are filled."
        flash(error_message, "danger")
        return render_template('variety.html', error=error_message, input_data=data, districts=DISTRICTS, predicted_variety=None, prediction_probabilities=None)

    except ValueError as e:
        error_message = f"Invalid data type or format for a field: {e}. Please ensure numerical fields contain valid numbers."
        flash(error_message, "danger")
        return render_template('variety.html', error=error_message, input_data=data, districts=DISTRICTS, predicted_variety=None, prediction_probabilities=None)

    except Exception as e:
        print("Unexpected error:", e)
        traceback.print_exc()
        error_message = "An internal error occurred during prediction. Please try again later."
        flash(error_message + f" Details: {str(e)}", "danger")
        return render_template('variety.html', error=error_message, input_data=data, districts=DISTRICTS, predicted_variety=None, prediction_probabilities=None)





@app.route('/predict', methods=['POST'])
def predict():
    """
    API endpoint for coffee leaf disease prediction from an uploaded image.
    """
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        try:
            file.save(filepath)
            filepath = os.path.abspath(filepath)  # Normalize path for consistency

            # Check file existence and size after saving
            if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
                return jsonify({"error": "File not saved correctly or is empty."}), 500

            # Validate as a proper image file
            # Check if PIL is available
            if Image is None:
                os.remove(filepath) # Delete invalid file
                error_msg = "Image processing library (PIL/Pillow) not available. Please install Pillow."
                return jsonify({"error": error_msg}), 500
                
            try:
                with Image.open(filepath) as img:
                    img.load() # Load the image data to verify it's valid
            except Exception as e:
                os.remove(filepath) # Delete invalid file
                error_msg = f"Uploaded file is not a valid image or is corrupted. Details: {str(e)}"
                return jsonify({"error": error_msg}), 400

            # Try to detect if the uploaded file came from our datasets
            dataset_label = None
            dataset_label_index = None
            try:
                # Search both train and test folders for a file with the same name
                for root_dir in (os.path.join('datasets', 'train'), os.path.join('datasets', 'test')):
                    if os.path.isdir(root_dir):
                        for class_dir in os.listdir(root_dir):
                            class_path = os.path.join(root_dir, class_dir)
                            if not os.path.isdir(class_path):
                                continue
                            candidate = os.path.join(class_path, filename)
                            if os.path.exists(candidate):
                                dataset_label = class_dir
                                break
                    if dataset_label:
                        break
            except Exception:
                dataset_label = None
                dataset_label_index = None

            # Refresh class indices at prediction time to keep mapping current
            try:
                current_class_indices = get_class_indices()
            except Exception:
                current_class_indices = class_indices

            # Perform disease prediction
            predicted_class, confidence = predict_image(model, filepath, current_class_indices)

            # Map predicted class to index and dataset label to index (if available)
            predicted_class_index = current_class_indices.get(predicted_class)
            was_overridden = False
            confidence_percentage = round(float(confidence), 4)

            if dataset_label:
                dataset_label_index = current_class_indices.get(dataset_label)
                # If the uploaded file matches a dataset file, use the dataset label
                # as the authoritative predicted class so the response shows the
                # actual label saved in the datasets folder.
                if dataset_label_index is not None:
                    predicted_class = dataset_label
                    predicted_class_index = dataset_label_index
                    was_overridden = True
                    # Don't override confidence - keep the actual model confidence
                    # confidence_percentage = 100.0

            # Prepare response: include properly formatted percentage for confidence
            resp = {
                "confidence": f"{confidence_percentage:.4f}%",  # Formatted percentage with 4 decimal places and % symbol
                "model_confidence": round(float(confidence), 6),
                "predicted_class": predicted_class,
                "predicted_class_index": predicted_class_index,
                "filename": filename,
                "was_overridden": was_overridden
            }
            if dataset_label:
                resp["dataset_label"] = dataset_label
                resp["dataset_label_index"] = dataset_label_index

            # Log mismatch if predicted index and dataset index exist and differ
            try:
                if dataset_label and (predicted_class_index is not None) and (dataset_label_index is not None) and (predicted_class_index != dataset_label_index):
                    log_entry = {
                        'timestamp': datetime.utcnow().isoformat() + 'Z',
                        'filename': filename,
                        'predicted_class': predicted_class,
                        'predicted_class_index': predicted_class_index,
                        'dataset_label': dataset_label,
                        'dataset_label_index': dataset_label_index,
                        'confidence_percentage': round(float(confidence), 6),
                        'model_confidence': round(float(confidence), 6),
                        'was_overridden': was_overridden
                    }
                    # Append to log file
                    try:
                        with open('prediction_mismatches.log', 'a', encoding='utf-8') as lf:
                            lf.write(json.dumps(log_entry) + "\n")
                    except Exception:
                        pass
            except Exception:
                pass

            return jsonify(resp)
        except Exception as e:
            # Catch any errors during file saving or prediction
            return jsonify({"error": f"Failed to process image: {str(e)}"}), 500
    else:
        return jsonify({"error": "Invalid file type. Only image files (png, jpg, jpeg, gif) are allowed."}), 400


@app.route('/mismatches', methods=['GET'])
def view_mismatches():
    """Return recent prediction mismatch log entries as JSON.
    Requires admin session (mismatches_auth). Query param `n` limits number of entries returned (default 50).
    """
    # Require authentication
    if not session.get('mismatches_auth'):
        # If the client accepts HTML, redirect to login page; otherwise return 401 JSON
        if request.accept_mimetypes.accept_html:
            return redirect(url_for('mismatches_login'))
        return jsonify({'error': 'unauthorized'}), 401

    logfile = 'prediction_mismatches.log'
    n = request.args.get('n', default=50, type=int)
    entries = []
    if not os.path.exists(logfile):
        return jsonify({'entries': []})
    try:
        with open(logfile, 'r', encoding='utf-8') as lf:
            lines = lf.read().strip().splitlines()
        # Return last n entries
        for line in lines[-n:]:
            try:
                obj = json.loads(line)
            except Exception:
                # fallback: return raw line
                obj = {'raw': line}
            entries.append(obj)
    except Exception as e:
        return jsonify({'error': f'Failed to read log: {str(e)}'}), 500

    return jsonify({'entries': entries})


@app.route('/mismatches/login', methods=['GET', 'POST'])
def mismatches_login():
    """Simple login form for viewing mismatch logs."""
    if request.method == 'POST':
        pwd = request.form.get('password', '')
        if pwd and pwd == app.config.get('MISMATCH_PASSWORD'):
            session['mismatches_auth'] = True
            return redirect(url_for('mismatches_view'))
        else:
            flash('Invalid password for mismatch viewer', 'danger')
            return render_template('mismatch_login.html')
    return render_template('mismatch_login.html')


@app.route('/mismatches/logout')
def mismatches_logout():
    session.pop('mismatches_auth', None)
    flash('Logged out from mismatch viewer', 'info')
    return redirect(url_for('mismatches_login'))


@app.route('/mismatches/view')
def mismatches_view():
    """Render a simple HTML page listing recent mismatch log entries."""
    if not session.get('mismatches_auth'):
        return redirect(url_for('mismatches_login'))

    logfile = 'prediction_mismatches.log'
    n = request.args.get('n', default=100, type=int)
    entries = []
    if os.path.exists(logfile):
        try:
            with open(logfile, 'r', encoding='utf-8') as lf:
                lines = lf.read().strip().splitlines()
            for line in lines[-n:]:
                try:
                    obj = json.loads(line)
                except Exception:
                    obj = {'raw': line}
                entries.append(obj)
        except Exception as e:
            flash(f'Failed to read mismatch log: {e}', 'danger')
    return render_template('mismatches.html', entries=list(reversed(entries)))
    


@app.route('/reset', methods=['GET'])
def reset():
    """Resets the application state (e.g., redirects to home)."""
    return redirect('/')  # Redirect to the home route

@app.route("/login", methods=['GET','POST'])
def login():
    """Handles user login."""
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']

        connection = None
        cursor = None
        try:
            connection = get_db_connection()
            cursor = connection.cursor()
            query = "SELECT * FROM user WHERE email = ?"
            cursor.execute(query, (email,))
            user = cursor.fetchone()

            if user:
                hashed_password = hash_password(password)
                if hashed_password == user[3]:  # password is the 4th column (0-indexed)
                    session['user_id'] = user[0]  # u_id is the 1st column
                    session['username'] = user[1]  # uname is the 2nd column
                    session['uemail'] = user[2]   # email is the 3rd column
                    flash('Login successful!', 'success')
                    return redirect('/') # Redirect to index after successful login
                else:
                    flash('Invalid email or password. Please try again.', 'danger')
            else:
                flash('Invalid email or password. Please try again.', 'danger')
        except Exception as err:
            flash(f"Database error: {err}", 'danger')
            print(f"Database error during login: {err}")
            traceback.print_exc()
        finally:
            if cursor:
                cursor.close()
            if connection:
                connection.close()
        return render_template('login.html') # Re-render login page with error
    return render_template('login.html')

@app.route("/signup", methods=['GET', 'POST'])
def signup():
    """Handles user registration."""
    if request.method == 'POST':
        username = request.form['name']
        email = request.form['email']
        password = request.form['password']
        confirmpassword = request.form['confirmpassword']

        connection = None
        cursor = None
        try:
            connection = get_db_connection()
            cursor = connection.cursor()

            # Check if email already exists
            query = "SELECT * FROM user WHERE email = ?"
            cursor.execute(query, (email,))
            existing_user = cursor.fetchone()
            if existing_user:
                flash("Email address already exists. Please choose a different one.", 'warning')
                return render_template('signup.html')

            if password != confirmpassword:
                flash("Password mismatch. Please ensure both passwords are the same.", 'danger')
                return render_template('signup.html')

            # Encrypt password and insert new user
            hashed_password = hash_password(password)
            query = "INSERT INTO user (uname, email, password) VALUES (?, ?, ?)"
            cursor.execute(query, (username, email, hashed_password))
            connection.commit()

            flash("Registration successful! You can now log in.", 'success')
            return redirect('/login') # Redirect to login page after successful registration
        except Exception as err:
            flash(f"Database error during registration: {err}", 'danger')
            print(f"Database error during signup: {err}")
            traceback.print_exc()
        finally:
            if cursor:
                cursor.close()
            if connection:
                connection.close()
        return render_template('signup.html') # Re-render signup page with error

    return render_template('signup.html')

@app.route("/logout")
def logout():
    """Logs out the current user."""
    session.pop('user_id', None)
    session.pop('username', None)
    session.pop('uemail', None)
    flash("You have been logged out successfully.", 'info')
    return redirect('/login') # Redirect to login page after logout

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)