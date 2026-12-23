import math
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the trained model once, when the app starts
MODEL_PATH = Path(__file__).parent / "linear.pkl"
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# name must match the model's column names exactly.
# min/max are typical values for this kind of data: change them to match yours.
FIELDS = [
    {"name": "Square_Footage", "label": "Square footage", "hint": "sq ft", "min": 500, "max": 5000, "step": 1, "default": 2000},
    {"name": "Num_Bedrooms", "label": "Bedrooms", "hint": "count", "min": 1, "max": 5, "step": 1, "default": 3},
    {"name": "Num_Bathrooms", "label": "Bathrooms", "hint": "count", "min": 1, "max": 3, "step": 1, "default": 2},
    {"name": "Year_Built", "label": "Year built", "hint": "year", "min": 1950, "max": 2022, "step": 1, "default": 2000},
    {"name": "Lot_Size", "label": "Lot size", "hint": "acres", "min": 0.1, "max": 5, "step": "any", "default": 1.5},
    {"name": "Garage_Size", "label": "Garage size", "hint": "cars", "min": 0, "max": 2, "step": 1, "default": 1},
    {"name": "Neighborhood_Quality", "label": "Neighborhood quality", "hint": "1 to 10", "min": 1, "max": 10, "step": 1, "default": 5},
]


@app.route("/", methods=["GET", "POST"])
def home():
    values = {f["name"]: f["default"] for f in FIELDS}
    prediction = error = None

    if request.method == "POST":
        try:
            row = {}
            for field in FIELDS:
                name = field["name"]
                values[name] = request.form.get(name, "").strip()
                try:
                    number = float(values[name])
                except ValueError:
                    raise ValueError(f"Enter a number for {field['label']}.")
                if not math.isfinite(number) or not field["min"] <= number <= field["max"]:
                    raise ValueError(
                        f"{field['label']} must be between {field['min']} and {field['max']}."
                    )
                row[name] = number

            data = pd.DataFrame([row], columns=model.feature_names_in_)
            price = float(model.predict(data)[0])
            prediction = f"${max(price, 0):,.0f}"
        except ValueError as exc:
            error = str(exc)

    return render_template(
        "index.html", fields=FIELDS, values=values, prediction=prediction, error=error
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
