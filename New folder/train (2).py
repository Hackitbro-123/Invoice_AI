from modeling_evaluation import (
    train_random_forest,
    evaluate_classifier
)

from data_preprocessing import (
    load_invoice_data,
    apply_labels,
    split_data,
    scale_features
)

import joblib


FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "Freight",
    "total_item_quantity",
    "total_item_dollars"
]

TARGET = "flag_invoice"


def main():

    # 1. Load the data
    df = load_invoice_data()

    # 2. Create invoice risk labels
    df = apply_labels(df)

    # 3. Split the data
    X_train, X_test, y_train, y_test = split_data(
        df,
        FEATURES,
        TARGET
    )

    # 4. Scale the features
    X_train_scaled, X_test_scaled = scale_features(
        X_train,
        X_test,
        "models/scaler.pkl"
    )

    # 5. Train and tune Random Forest
    grid_search = train_random_forest(
        X_train_scaled,
        y_train
    )

    # 6. Evaluate the best model
    evaluate_classifier(
        grid_search.best_estimator_,
        X_test_scaled,
        y_test,
        "Random Forest Classifier"
    )

    # 7. Save the best model
    joblib.dump(
        grid_search.best_estimator_,
        "models/predict_flag_invoice.pkl"
    )


if __name__ == "__main__":
    main()