import joblib
import pandas as pd

MODEL_PATH = (
    r"E:\Shree\360Digitmg\Projects_for_JOB\Data Science Projects\2 - Regression\Invoice_AI\Invoice_Flagging\models\predict_flag_invoice.pkl"
)

SCALER_PATH = (
    r"E:\Shree\360Digitmg\Projects_for_JOB\Data Science Projects\2 - Regression\Invoice_AI\Invoice_Flagging\models\scaler.pkl"
)


def load_model():
    return joblib.load(MODEL_PATH)


def load_scaler():
    return joblib.load(SCALER_PATH)


def predict_invoice_flag(input_data):

    model = load_model()
    scaler = load_scaler()

    input_df = pd.DataFrame(input_data)

    # Keep exactly the same feature order used during training
    input_df = input_df[
        [
            "invoice_quantity",
            "invoice_dollars",
            "Freight",
            "total_item_quantity",
            "total_item_dollars"
        ]
    ]

    # Scale the input
    input_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_scaled)

    input_df["flag_invoice"] = prediction

    return input_df


if __name__ == "__main__":

    sample_data = {
        "invoice_quantity": [500, 250, 100, 20],
        "invoice_dollars": [18500, 9000, 3000, 200],
        "Freight": [500, 250, 100, 20],
        "total_item_quantity": [500, 250, 100, 20],
        "total_item_dollars": [18500, 9000, 3000, 200]
    }

    prediction = predict_invoice_flag(sample_data)

    print(prediction)