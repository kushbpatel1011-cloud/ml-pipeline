import yaml
import joblib
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Goal 2: load hyperparameters from params.yaml
with open("params.yaml") as f:
    params = yaml.safe_load(f)

# Data (replace with your own dataset)
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=params["data"]["test_size"],
    random_state=params["data"]["random_state"],
)

# Train using params
model = RandomForestClassifier(**params["model"])
model.fit(X_train, y_train)
print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))

# Goal 3: export serialized model
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/model.pkl")
print("Saved to models/model.pkl")
