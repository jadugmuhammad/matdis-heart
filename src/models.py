from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier

from src.data import (
    FEATURE_LABELS,
    SEED,
    build_split,
    format_decimal,
    format_feature_value,
    load_data,
    oversample,
)


@dataclass(frozen=True)
class ScenarioSpec:
    id: str
    model_family: str
    drop_duplicates: bool
    use_smote: bool
    label: str
    preprocessing_label: str


SCENARIO_SPECS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        id="dt_raw",
        model_family="Decision Tree",
        drop_duplicates=False,
        use_smote=False,
        label="Decision Tree, data mentah",
        preprocessing_label="Data mentah",
    ),
    ScenarioSpec(
        id="dt_dedup",
        model_family="Decision Tree",
        drop_duplicates=True,
        use_smote=False,
        label="Decision Tree, hapus duplikat",
        preprocessing_label="Hapus duplikat",
    ),
    ScenarioSpec(
        id="dt_dedup_smote",
        model_family="Decision Tree",
        drop_duplicates=True,
        use_smote=True,
        label="Decision Tree, hapus duplikat + SMOTE",
        preprocessing_label="Hapus duplikat + SMOTE",
    ),
    ScenarioSpec(
        id="rf_raw",
        model_family="Random Forest",
        drop_duplicates=False,
        use_smote=False,
        label="Random Forest, data mentah",
        preprocessing_label="Data mentah",
    ),
    ScenarioSpec(
        id="rf_dedup",
        model_family="Random Forest",
        drop_duplicates=True,
        use_smote=False,
        label="Random Forest, hapus duplikat",
        preprocessing_label="Hapus duplikat",
    ),
    ScenarioSpec(
        id="rf_dedup_smote",
        model_family="Random Forest",
        drop_duplicates=True,
        use_smote=True,
        label="Random Forest, hapus duplikat + SMOTE",
        preprocessing_label="Hapus duplikat + SMOTE",
    ),
)

SCENARIO_LOOKUP: dict[tuple[str, str], str] = {
    (spec.model_family, spec.preprocessing_label): spec.id
    for spec in SCENARIO_SPECS
}


@dataclass
class ScenarioResult:
    spec: ScenarioSpec
    model: DecisionTreeClassifier | RandomForestClassifier
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_pred: np.ndarray
    accuracy: float
    confusion_matrix: np.ndarray
    oob_score: float | None
    seen_in_train: int
    feature_names: list[str]


@dataclass(frozen=True)
class PathStep:
    step: int
    node_id: int
    feature_code: str
    feature_label: str
    threshold: float
    patient_value: float
    patient_value_display: str
    question: str
    answer: str
    next_node_id: int
    n_samples: int
    class_0_prop: float
    class_1_prop: float


@dataclass(frozen=True)
class LeafInfo:
    node_id: int
    n_samples: int
    class_0_prop: float
    class_1_prop: float
    predicted_class: int


@dataclass(frozen=True)
class PathExplanation:
    steps: list[PathStep]
    leaf: LeafInfo
    node_ids: list[int]
    edge_pairs: list[tuple[int, int]]
    predicted_class: int


def count_seen_in_train(X_train: pd.DataFrame, X_test: pd.DataFrame) -> int:
    train_rows = set(X_train.itertuples(index=False, name=None))
    return sum(1 for row in X_test.itertuples(index=False, name=None) if row in train_rows)


def _train_scenario(df: pd.DataFrame, spec: ScenarioSpec) -> ScenarioResult:
    X_train, X_test, y_train, y_test = build_split(df, drop_duplicates=spec.drop_duplicates)
    seen_in_train = count_seen_in_train(X_train, X_test)

    if spec.use_smote:
        X_train, y_train = oversample(X_train, y_train)

    if spec.model_family == "Decision Tree":
        model = DecisionTreeClassifier(random_state=SEED)
    else:
        model = RandomForestClassifier(
            random_state=SEED,
            n_estimators=100,
            max_features="sqrt",
            oob_score=True,
        )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    oob = float(model.oob_score_) if hasattr(model, "oob_score_") else None

    return ScenarioResult(
        spec=spec,
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_pred=y_pred,
        accuracy=acc,
        confusion_matrix=cm,
        oob_score=oob,
        seen_in_train=seen_in_train,
        feature_names=list(X_train.columns),
    )


def get_scenarios(df: pd.DataFrame | None = None) -> dict[str, ScenarioResult]:
    source_df = load_data() if df is None else df
    return {spec.id: _train_scenario(source_df, spec) for spec in SCENARIO_SPECS}


def _normalized_node_props(tree_struct, node_id: int) -> tuple[float, float]:
    # scikit-learn may store counts or normalized weights in tree_.value depending on version.
    values = tree_struct.value[node_id][0]
    total = float(values.sum())
    if total <= 0:
        return 0.0, 0.0
    return float(values[0] / total), float(values[1] / total)


def explain_path(
    tree: DecisionTreeClassifier,
    x: pd.DataFrame,
    feature_labels: dict[str, str] | None = None,
    feature_names: list[str] | None = None,
) -> PathExplanation:
    """Trace one tree's decision path from root to leaf using the same input contract as predict."""
    labels = FEATURE_LABELS if feature_labels is None else feature_labels
    names = list(x.columns) if feature_names is None else list(feature_names)

    # Estimators inside RandomForestClassifier are fitted without feature names.
    model_input = x if hasattr(tree, "feature_names_in_") else x.to_numpy()
    visited_set = set(tree.decision_path(model_input).indices.tolist())
    predicted_class = int(tree.predict(model_input)[0])

    tree_struct = tree.tree_
    node_id = 0
    node_ids = [0]
    edge_pairs: list[tuple[int, int]] = []
    steps: list[PathStep] = []
    step_num = 1

    while int(tree_struct.children_left[node_id]) != -1:
        feat_idx = int(tree_struct.feature[node_id])
        feat_code = names[feat_idx]
        feat_label = labels.get(feat_code, feat_code)
        threshold = float(tree_struct.threshold[node_id])
        raw_val = float(x.iloc[0][feat_code])

        # scikit-learn evaluates tree splits in float32 precision.
        go_left = bool(np.float32(raw_val) <= threshold)
        next_node = int(
            tree_struct.children_left[node_id]
            if go_left
            else tree_struct.children_right[node_id]
        )
        if next_node not in visited_set:
            raise RuntimeError(
                f"Path mismatch at node {node_id}: expected {next_node} in decision_path {sorted(visited_set)}"
            )

        prop_0, prop_1 = _normalized_node_props(tree_struct, node_id)
        threshold_txt = format_decimal(threshold, decimals=2, trim_zeros=True)
        question = f"{feat_label} ({feat_code}) <= {threshold_txt}"

        steps.append(
            PathStep(
                step=step_num,
                node_id=node_id,
                feature_code=feat_code,
                feature_label=feat_label,
                threshold=threshold,
                patient_value=raw_val,
                patient_value_display=format_feature_value(feat_code, raw_val),
                question=question,
                answer="Ya" if go_left else "Tidak",
                next_node_id=next_node,
                n_samples=int(tree_struct.n_node_samples[node_id]),
                class_0_prop=prop_0,
                class_1_prop=prop_1,
            )
        )
        edge_pairs.append((node_id, next_node))
        node_ids.append(next_node)
        node_id = next_node
        step_num += 1

    leaf_prop_0, leaf_prop_1 = _normalized_node_props(tree_struct, node_id)
    leaf = LeafInfo(
        node_id=node_id,
        n_samples=int(tree_struct.n_node_samples[node_id]),
        class_0_prop=leaf_prop_0,
        class_1_prop=leaf_prop_1,
        predicted_class=predicted_class,
    )

    return PathExplanation(
        steps=steps,
        leaf=leaf,
        node_ids=node_ids,
        edge_pairs=edge_pairs,
        predicted_class=predicted_class,
    )


def forest_votes(forest: RandomForestClassifier, x: pd.DataFrame) -> dict:
    """Collect individual predictions from all trees alongside the forest probability and decision."""
    x_arr = x.to_numpy()
    tree_preds = [int(est.predict(x_arr)[0]) for est in forest.estimators_]
    votes_1 = sum(1 for pred in tree_preds if pred == 1)
    votes_0 = len(tree_preds) - votes_1
    mean_proba_1 = float(forest.predict_proba(x)[0, 1])
    predicted_class = int(forest.predict(x)[0])
    return {
        "tree_predictions": tree_preds,
        "votes_class_1": votes_1,
        "votes_class_0": votes_0,
        "mean_proba_class_1": mean_proba_1,
        "predicted_class": predicted_class,
    }
