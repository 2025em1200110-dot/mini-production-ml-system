
import pandas as pd
import joblib
import logging
import argparse

# Set up logging
logging.basicConfig(level=logging.INFO)

# Load saved model and preprocessing
model = joblib.load("artifacts/churn_model.joblib")
preprocessor = joblib.load("artifacts/preprocessor.joblib")

def predict_batch(input_file, output_file):
    try:
        logging.info("Starting batch prediction")

        # Read customer data
        data = pd.read_csv(input_file)

        # Keep customer IDs
        customer_ids = data["customerID"]

        # Remove ID before prediction
        features = data.drop("customerID", axis=1)
        features = features.fillna(0)

        # Preprocess data
        processed_data = preprocessor.transform(features)

        # Predict churn
        predictions = model.predict(processed_data)
        probabilities = model.predict_proba(processed_data)[:, 1]

        # Save results
        results = pd.DataFrame({
            "customerID": customer_ids,
            "Churn_Prediction": predictions,
            "Churn_Probability": probabilities
        })

        results["Churn_Prediction"] = results["Churn_Prediction"].map(
            {0: "No", 1: "Yes"}
        )

        results.to_csv(output_file, index=False)

        logging.info("Predictions saved successfully")
        logging.info("Total records processed: %d", len(results))

    except Exception as e:
        logging.error("Prediction failed: %s", e)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("input_file")
    parser.add_argument("output_file")

    args = parser.parse_args()

    predict_batch(args.input_file, args.output_file)

