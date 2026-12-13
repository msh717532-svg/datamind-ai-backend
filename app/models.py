from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier


MODEL_NAMES = {
    "decision_tree",
    "random_forest",
    "logistic_regression",
    "knn",
    "svm",
    "gradient_boosting",
}


def create_classifier(name: str, training_rows: int):
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=42)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    if name == "logistic_regression":
        return LogisticRegression(max_iter=2000)
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=min(5, training_rows))
    if name == "svm":
        return SVC()
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=42)
    raise ValueError(f"Unknown model: {name}")


def create_pipeline(frame, model_name: str, training_rows: int) -> Pipeline:
    numeric_columns = frame.select_dtypes(include="number").columns.tolist()
    categorical_columns = [column for column in frame.columns if column not in numeric_columns]
    transformers = []

    if numeric_columns:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            )
        )
    if categorical_columns:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            )
        )

    preprocessing = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("classifier", create_classifier(model_name, training_rows)),
        ]
    )
