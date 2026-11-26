import warnings
import numpy as np
import pytest

from src.data import FEATURE_LABELS, compute_feature_bounds, format_decimal, format_percent, load_data
from src.diagram import layout_tree, tree_chart
from src.models import count_seen_in_train, explain_path, forest_votes, get_scenarios


@pytest.fixture(scope="module")
def scenarios():
    return get_scenarios(load_data())


def test_non_smote_metrics_and_oob_match_reference(scenarios):
    expected = {
        "dt_raw": (820, 205, 98.54, [[100, 0], [3, 102]], None),
        "dt_dedup": (241, 61, 80.33, [[22, 6], [6, 27]], None),
        "rf_raw": (820, 205, 100.00, [[100, 0], [0, 105]], 0.9939),
        "rf_dedup": (241, 61, 75.41, [[20, 8], [7, 26]], 0.8133),
    }

    for scenario_id, (n_train, n_test, acc_pct, cm, oob) in expected.items():
        res = scenarios[scenario_id]
        assert len(res.X_train) == n_train
        assert len(res.X_test) == n_test
        assert round(res.accuracy * 100, 2) == acc_pct
        assert res.confusion_matrix.tolist() == cm
        if oob is not None:
            assert round(res.oob_score, 4) == oob


def test_smote_sizes_and_reference_comparison(scenarios):
    smote_reference = {
        "dt_dedup_smote": 75.41,
        "rf_dedup_smote": 78.69,
    }
    for scenario_id, ref_pct in smote_reference.items():
        res = scenarios[scenario_id]
        assert len(res.X_train) == 262
        assert len(res.X_test) == 61
        counts = res.y_train.value_counts().to_dict()
        assert counts == {0: 131, 1: 131}
        actual_pct = round(res.accuracy * 100, 2)
        if actual_pct != ref_pct:
            diff = actual_pct - ref_pct
            print(f"{scenario_id} accuracy diff vs reference: {diff:+.2f} percentage points")


def test_seen_in_train_leakage_counts(scenarios):
    assert count_seen_in_train(scenarios["dt_raw"].X_train, scenarios["dt_raw"].X_test) == 202
    assert count_seen_in_train(scenarios["rf_raw"].X_train, scenarios["rf_raw"].X_test) == 202
    assert count_seen_in_train(scenarios["dt_dedup"].X_train, scenarios["dt_dedup"].X_test) == 0
    assert count_seen_in_train(scenarios["rf_dedup"].X_train, scenarios["rf_dedup"].X_test) == 0


def test_decision_tree_paths_match_apply_and_predict(scenarios):
    for scenario_id in ("dt_raw", "dt_dedup", "dt_dedup_smote"):
        res = scenarios[scenario_id]
        tree = res.model
        for idx in range(len(res.X_test)):
            row_df = res.X_test.iloc[[idx]]
            explanation = explain_path(tree, row_df, FEATURE_LABELS, res.feature_names)
            expected_leaf = int(tree.apply(row_df)[0])
            expected_pred = int(tree.predict(row_df)[0])
            assert explanation.leaf.node_id == expected_leaf
            assert explanation.leaf.predicted_class == expected_pred
            assert explanation.predicted_class == expected_pred


def test_random_forest_votes_and_predict_proba_consistency(scenarios):
    for scenario_id in ("rf_raw", "rf_dedup", "rf_dedup_smote"):
        res = scenarios[scenario_id]
        forest = res.model
        for idx in range(min(15, len(res.X_test))):
            row_df = res.X_test.iloc[[idx]]
            votes = forest_votes(forest, row_df)
            assert votes["votes_class_0"] + votes["votes_class_1"] == 100
            proba = forest.predict_proba(row_df)[0]
            assert int(np.argmax(proba)) == int(forest.predict(row_df)[0])
            assert votes["predicted_class"] == int(forest.predict(row_df)[0])


def test_layout_tree_invariants(scenarios):
    trees = [
        scenarios["dt_raw"].model,
        scenarios["dt_dedup"].model,
        scenarios["dt_dedup_smote"].model,
        scenarios["rf_dedup"].model.estimators_[0],
    ]
    for tree in trees:
        layout = layout_tree(tree)
        tree_struct = tree.tree_

        leaf_xs = [node.x for node in layout.nodes.values() if node.is_leaf]
        assert sorted(leaf_xs) == list(range(len(leaf_xs)))

        for node_id, node in layout.nodes.items():
            if not node.is_leaf:
                left_id = int(tree_struct.children_left[node_id])
                right_id = int(tree_struct.children_right[node_id])
                expected_x = (layout.nodes[left_id].x + layout.nodes[right_id].x) / 2.0
                assert node.x == pytest.approx(expected_x)

        assert len(layout.edges) == tree_struct.node_count - 1
        assert layout.nodes[0].y == 0
        for edge in layout.edges:
            assert layout.nodes[edge.child_id].y == layout.nodes[edge.parent_id].y + 1


def test_tree_chart_highlighted_nodes_and_serialization(scenarios):
    df = load_data()
    bounds = compute_feature_bounds(df)
    default_row = df.drop(columns="target").iloc[[0]].copy()
    for col, info in bounds.items():
        default_row[col] = info["default"]

    for scenario_id, res in scenarios.items():
        if res.spec.model_family == "Decision Tree":
            tree = res.model
            model_input = default_row
            show_counts = True
        else:
            tree = res.model.estimators_[0]
            model_input = default_row.to_numpy()
            show_counts = False

        path_info = explain_path(tree, default_row, FEATURE_LABELS, res.feature_names)
        expected_nodes = set(tree.decision_path(model_input).indices.tolist())
        assert set(path_info.node_ids) == expected_nodes

        chart = tree_chart(
            tree,
            default_row,
            FEATURE_LABELS,
            path_info=path_info,
            show_sample_counts=show_counts,
        )
        spec = chart.to_dict()
        assert "layer" in spec

        highlighted_ids = set()
        for layer in spec["layer"]:
            if layer.get("mark", {}).get("type") == "circle":
                # Check active layers by matching their opacity 1.0 and reading inline data.
                if layer.get("mark", {}).get("opacity") == 1.0:
                    data_name = layer["data"]["name"]
                    rows = spec["datasets"][data_name]
                    highlighted_ids.update(r["node_id"] for r in rows)
        assert highlighted_ids == expected_nodes


def test_indonesian_formatting_and_no_feature_name_warnings(scenarios):
    assert format_percent(0.9854, 2) == "98,54%"
    assert format_decimal(150.5, 1) == "150,5"

    row = scenarios["rf_dedup"].X_test.iloc[[0]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for res in scenarios.values():
            _ = res.model.predict(row)
            if res.spec.model_family == "Random Forest":
                _ = forest_votes(res.model, row)
                _ = explain_path(
                    res.model.estimators_[0], row, FEATURE_LABELS, res.feature_names
                )
            else:
                _ = explain_path(res.model, row, FEATURE_LABELS, res.feature_names)

    feature_warnings = [
        w for w in caught if "does not have valid feature names" in str(w.message)
    ]
    assert feature_warnings == []
