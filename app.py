
import joblib
import pandas as pd
from flask import Flask, request, render_template, jsonify

app = Flask(__name__)

# -----------------------------------
# 1. LOAD MACHINE LEARNING ARTIFACTS
# -----------------------------------

model = joblib.load("model/car_price_model.pkl")
encoder = joblib.load("model/car_encoder.pkl")

numerical_columns = joblib.load("model/numerical_columns.pkl")
categorical_columns = joblib.load("model/categorical_columns.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")

print("Model loaded successfully!")
print("Encoder loaded successfully!")
print("All preprocessing files loaded successfully!")


# -----------------------------------
# 2. LOAD CLEANED DATASET
# -----------------------------------

car_data = pd.read_csv("dataset/cleaned_cardata.csv")

# Get unique manufacturers
makes = sorted(
    car_data["Make"].dropna().unique().tolist()
)

# Get unique fuel types
fuel_types = sorted(
    car_data["Fuel Type"].dropna().unique().tolist()
)

# Get unique transmission types
transmissions = sorted(
    car_data["Transmission"].dropna().unique().tolist()
)

# Get minimum values from the dataset
min_values = {
    "Engine": car_data["Engine"].min(),
    "Max Power": car_data["Max Power"].min(),
    "Max Torque": car_data["Max Torque"].min(),
    "Fuel Tank Capacity": car_data["Fuel Tank Capacity"].min()
}

print("Dataset loaded successfully!")
print("Total car manufacturers:", len(makes))


# -----------------------------------
# 3. HOME PAGE AND PRICE PREDICTION
# -----------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        try:
            # Collect categorical inputs
            categorical_data = {}

            for col in categorical_columns:
                categorical_data[col] = request.form[col]

            # Collect numerical inputs
            numerical_data = {}

            for col in numerical_columns:
                numerical_data[col] = float(request.form[col])

            # Convert inputs into DataFrames
            categorical_df = pd.DataFrame([categorical_data])
            numerical_df = pd.DataFrame([numerical_data])

            # Encode categorical features
            encoded_data = encoder.transform(categorical_df)

            encoded_df = pd.DataFrame(
                encoded_data.toarray(),
                columns=encoder.get_feature_names_out(categorical_columns)
            )

            # Combine encoded and numerical features
            final_data = pd.concat(
                [encoded_df, numerical_df],
                axis=1
            )

            # Match training feature order
            final_data = final_data.reindex(
                columns=feature_columns,
                fill_value=0
            )

            # Predict car price
            prediction = model.predict(final_data)[0]

            return render_template(
    "result.html",
    prediction=prediction,
    make=categorical_data["Make"],
    model=categorical_data["Model"]
)

        except Exception as e:
            return f"Prediction Error: {str(e)}", 400

    return render_template(
    "index.html",
    makes=makes,
    fuel_types=fuel_types,
    transmissions=transmissions,
    min_values=min_values
)


# -----------------------------------
# 4. GET MODELS BASED ON MAKE
# -----------------------------------

@app.route("/get_models/<make>")
def get_models(make):

    models = sorted(
        car_data.loc[
            car_data["Make"] == make,
            "Model"
        ].dropna().unique().tolist()
    )

    return jsonify(models)


# -----------------------------------
# 5. RUN FLASK APPLICATION
# -----------------------------------

if __name__ == "__main__":
    app.run()


