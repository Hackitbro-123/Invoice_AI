import joblib
from pathlib import Path

from data_preprocessing import load_vendor_invoice_data, prepare_features, split_data
from model_evaluation import(
    train_linear_regression,
    train_decission_tree,
    train_random_forest,
    evaluate_model
)

def main():
    db_path = ("E:\Shree\360Digitmg\Projects_for_JOB\Databases\2 - Data Science\2 - Regression\1 - Invoice_AI\inventory.db")
    model_dir = Path("models")
    model_dir.mkdir(exist_ok = True)
    
    # Load the data
    df = load_vendor_invoice_data(db_path)
    
    # Prepare the data
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X,y)
    
    # Train the models
    lr_model = train_linear_regression(X_train, y_train)
    dt_model = train_decission_tree(X_train, y_train)
    rf_model = train_random_forest(X_train, y_train)
    
    # Evaluate the models
    results = []
    results.append(evaluate_model(lr_model, X_test, y_test, "Linear Regression"))
    results.append(evaluate_model(dt_model, X_test, y_test, "Desision Tree Regression"))
    results.append(evaluate_model(rf_model, X_test, y_test, "Random Forest Regression"))
    
    # Select the best model (lowest MAE)
    best_model_info = min(results, key = lambda x: x["mae"])
    best_model_name = best_model_info["model_name"]
    
    best_model = {
        "Linear Regression" : lr_model,
        "Desision Tree": dt_model,
        "Random Forest": rf_model
    }[best_model_name]
    
    # Save the best model
    model_path = model_dir / "predict_freight_model.pkl"
    joblib.dump(best_model, model_path)
    
    print(f"\n Best model saved: {best_model_name}")
    print(f"Model path: {model_path}")
    
if __name__ == "__main__":
    main()