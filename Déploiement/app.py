import numpy as np
import pandas as pd
from flask import Flask, request, render_template
import joblib
import json
import os

app = Flask(__name__)
model = joblib.load(open('svm_model.pkl', 'rb'))

# Charger ou créer un fichier de mapping
MAPPING_FILE = "mappings.json"

if os.path.exists(MAPPING_FILE):
    with open(MAPPING_FILE, "r") as f:
        mappings = json.load(f)
else:
    mappings = {"state_mapping": {}, "county_mapping": {}}

# Fonction pour encoder dynamiquement une valeur catégorielle
def encode_value(value, mapping_dict):
    if value not in mapping_dict:
        mapping_dict[value] = len(mapping_dict)  # Attribuer un ID unique
        with open(MAPPING_FILE, "w") as f:
            json.dump(mappings, f)  # Sauvegarder les mappings mis à jour
    return mapping_dict[value]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    features = []

    # Récupérer et encoder les valeurs du formulaire
    state_name = request.form.get("state_name", "").strip()
    county_name = request.form.get("county_name", "").strip()
    state_value = encode_value(state_name, mappings["state_mapping"])
    county_value = encode_value(county_name, mappings["county_mapping"])

    # Ajouter les valeurs encodées
    features.append(state_value)
    features.append(county_value)

    # Liste des variables numériques attendues
    column_names = [
        "Some_college_or_associate's_degree,_2015-19",
        "Births_2019",
        "POP_ESTIMATE_2019",
        "Civilian_labor_force_2019",
        "Deaths_2019",
        "Employed_2019",
        "Bachelor's_degree_or_higher,_2015-19",
        "GQ_ESTIMATES_2019",
        "Percent_of_adults_with_a_bachelor's_degree_or_higher,_2015-19",
        "Percent_of_adults_with_a_high_school_diploma_only,_2015-19",

    ]

    # Récupérer et convertir les valeurs en float
    for feature in column_names:
        value = request.form.get(feature, "0")
        try:
            features.append(float(value))
        except ValueError:
            features.append(0.0)

    # Vérification du nombre de features
    if len(features) != 12:
        return render_template('index.html', prediction_text="Erreur : nombre de features incorrect.")

    # Transformer en DataFrame
    final_features = pd.DataFrame([features], columns=["state_name", "county_name"] + column_names)

    # Prédiction avec le modèle SVM
    prediction = model.predict(final_features)

    # Affichage du résultat
    prediction_text = f"In {county_name} of {state_name}, the {'Republican' if prediction[0] == 1 else 'Democratic'} party will elect."

    return render_template('index.html', prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
