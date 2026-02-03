import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Paths
PARAMS = Path("src/params.yaml")
DATA = Path("data/data.csv")
REPORTS_DIR = Path("reports")
REPORT_FILE = REPORTS_DIR / "report.csv"

# Load params
params = yaml.safe_load(PARAMS.read_text())

test_size = params["training"]["test_size"]
random_state = params["training"]["random_state"]
max_iter = params["training"]["max_iter"]
model_type = params["model"]["type"]

mlflow.set_tracking_uri("http://127.0.0.1:5000")

# Load dataset
df = pd.read_csv(DATA)
X = df[["age", "income"]]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=random_state,
)

with mlflow.start_run():
    model = LogisticRegression(max_iter=max_iter)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)

    mlflow.log_param("model_type", model_type)
    mlflow.log_param("max_iter", max_iter)
    mlflow.log_param("test_size", test_size)
    mlflow.log_param("random_state", random_state)
    mlflow.log_metric("accuracy", acc)

    mlflow.sklearn.log_model(
        model,
        "model",
        registered_model_name="CustomerChurnModel",
    )

    # --- DVC OUTPUT CREATION (REQUIRED) ---
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_df = pd.DataFrame(
        {
            "model_type": [model_type],
            "accuracy": [acc],
            "test_size": [test_size],
            "random_state": [random_state],
            "max_iter": [max_iter],
        }
    )
    report_df.to_csv(REPORT_FILE, index=False)
    # -------------------------------------

    print("Accuracy:", acc)
