from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

def train_linear_regression(X_train, y_train):
    model_1 = LinearRegression()
    model_1.fit(X_train,y_train)
    return model_1


def train_decision_tree(X_train, y_train, max_depth = 5):
    model_2 = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
    model_2.fit(X_train,y_train)
    return model_2
    
def train_random_forest(X_train, y_train, max_depth = 6):
    model_3 = RandomForestRegressor(max_depth = max_depth, random_state=42)
    model_3.fit(X_train,y_train)
    return model_3

def evaluate_model(model, X_test, y_test, model_name: str) -> dict:
    """
    Evaluate regression model and return metrics.
    """
    
    preds = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    r2 = r2_score(y_test,preds) * 100
        
    print(f"\n {model_name} Performance:")
    print(f"MAE : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R2 : {r2:.2f}%")
    
    return {
        "model_name": model_name,
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    }