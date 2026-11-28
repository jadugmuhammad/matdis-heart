from dataclasses import dataclass
import altair as alt
import numpy as np
import pandas as pd

from src.data import format_decimal, format_feature_value, format_percent
from src.models import PathExplanation, explain_path

CLASS_0_LABEL = "Kelas 0: Tidak terindikasi"
CLASS_1_LABEL = "Kelas 1: Terindikasi"

PATH_COLOR = "#1D4ED8"
NON_PATH_EDGE_COLOR = "#CBD5E1"
NON_PATH_NODE_COLOR = "#CBD5E1"
CLASS_0_COLOR = "#0F766E"
CLASS_1_COLOR = "#B42318"
HIGHLIGHT_STROKE = "#0F172A"


@dataclass(frozen=True)
class NodeLayout:
    node_id: int
    x: float
    y: int
    is_leaf: bool
    feature_idx: int
    threshold: float
    n_samples: int
    class_0_prop: float
    class_1_prop: float
    leaf_class: int | None


@dataclass(frozen=True)
class EdgeLayout:
    parent_id: int
    child_id: int
    x1: float
    y1: int
    x2: float
    y2: int
    is_left: bool


@dataclass(frozen=True)
class TreeLayout:
    nodes: dict[int, NodeLayout]
    edges: list[EdgeLayout]
    n_leaves: int
    max_depth: int


def _normalized_props(tree_struct, node_id: int) -> tuple[float, float]:
    values = tree_struct.value[node_id][0]
    total = float(values.sum())
    if total <= 0:
        return 0.0, 0.0
    return float(values[0] / total), float(values[1] / total)


def layout_tree(tree) -> TreeLayout:
    """Compute node coordinates without UI dependencies so layout invariants can be tested directly."""
    tree_struct = tree.tree_
    nodes: dict[int, NodeLayout] = {}
    edges: list[EdgeLayout] = []
    leaf_counter = 0
    max_depth = 0

    def walk(node_id: int, depth: int) -> float:
        nonlocal leaf_counter, max_depth
        max_depth = max(max_depth, depth)
        left_id = int(tree_struct.children_left[node_id])
        right_id = int(tree_struct.children_right[node_id])
        is_leaf = left_id == -1
        prop_0, prop_1 = _normalized_props(tree_struct, node_id)
        n_samples = int(tree_struct.n_node_samples[node_id])

        if is_leaf:
            x_pos = float(leaf_counter)
            leaf_counter += 1
            leaf_class = int(np.argmax([prop_0, prop_1]))
            nodes[node_id] = NodeLayout(
                node_id=node_id,
                x=x_pos,
                y=depth,
                is_leaf=True,
                feature_idx=-2,
                threshold=-2.0,
                n_samples=n_samples,
                class_0_prop=prop_0,
                class_1_prop=prop_1,
                leaf_class=leaf_class,
            )
            return x_pos

        x_left = walk(left_id, depth + 1)
        x_right = walk(right_id, depth + 1)
        x_pos = (x_left + x_right) / 2.0

        nodes[node_id] = NodeLayout(
            node_id=node_id,
            x=x_pos,
            y=depth,
            is_leaf=False,
            feature_idx=int(tree_struct.feature[node_id]),
            threshold=float(tree_struct.threshold[node_id]),
            n_samples=n_samples,
            class_0_prop=prop_0,
            class_1_prop=prop_1,
            leaf_class=None,
        )
        edges.append(
            EdgeLayout(
                parent_id=node_id,
                child_id=left_id,
                x1=x_pos,
                y1=depth,
                x2=x_left,
                y2=depth + 1,
                is_left=True,
            )
        )
        edges.append(
            EdgeLayout(
                parent_id=node_id,
                child_id=right_id,
                x1=x_pos,
                y1=depth,
                x2=x_right,
                y2=depth + 1,
                is_left=False,
            )
        )
        return x_pos

    walk(0, 0)
    return TreeLayout(nodes=nodes, edges=edges, n_leaves=leaf_counter, max_depth=max_depth)


def tree_chart(
    tree,
    x: pd.DataFrame,
    feature_labels: dict[str, str],
    path_info: PathExplanation | None = None,
    show_sample_counts: bool = True,
) -> alt.Chart:
    """Build an interactive Altair tree diagram highlighting the path returned by explain_path."""
    feature_names = list(x.columns)
    path = (
        explain_path(tree, x, feature_labels=feature_labels, feature_names=feature_names)
        if path_info is None
        else path_info
    )
    layout = layout_tree(tree)

    path_nodes = set(path.node_ids)
    step_by_node = {step.node_id: step for step in path.steps}
    edge_answer_by_pair = {
        (step.node_id, step.next_node_id): step.answer for step in path.steps
    }
    path_edges = set(path.edge_pairs)

    edge_rows = []
    for edge in layout.edges:
        pair = (edge.parent_id, edge.child_id)
        on_path = pair in path_edges
        edge_rows.append(
            {
                "x1": edge.x1,
                "y1": edge.y1,
                "x2": edge.x2,
                "y2": edge.y2,
                "xm": (edge.x1 + edge.x2) / 2.0,
                "ym": (edge.y1 + edge.y2) / 2.0,
                "on_path": on_path,
                "branch_label": edge_answer_by_pair.get(pair, ""),
            }
        )
    edge_df = pd.DataFrame(edge_rows)

    node_rows = []
    for node_id, node in sorted(layout.nodes.items()):
        on_path = node_id in path_nodes
        prop_text = (
            f"Kelas 0: {format_percent(node.class_0_prop, 1)} | "
            f"Kelas 1: {format_percent(node.class_1_prop, 1)}"
        )
        samples_text = str(node.n_samples) if show_sample_counts else "Tidak ditampilkan"

        if node.is_leaf:
            class_label = CLASS_1_LABEL if node.leaf_class == 1 else CLASS_0_LABEL
            short_label = f"Daun: Kelas {node.leaf_class}" if on_path else ""
            node_rows.append(
                {
                    "node_id": node_id,
                    "x": node.x,
                    "y": node.y,
                    "is_leaf": True,
                    "on_path": on_path,
                    "node_role": "Daun",
                    "leaf_class_label": class_label,
                    "short_label": short_label,
                    "detail_title": class_label,
                    "patient_value": "-",
                    "prop_text": prop_text,
                    "samples_text": samples_text,
                }
            )
        else:
            feat_code = feature_names[node.feature_idx]
            feat_label = feature_labels.get(feat_code, feat_code)
            threshold_txt = format_decimal(node.threshold, decimals=2, trim_zeros=True)
            patient_val_txt = format_feature_value(feat_code, float(x.iloc[0][feat_code]))
            question_full = f"{feat_label} ({feat_code}) <= {threshold_txt}"
            short_label = f"{feat_code} <= {threshold_txt}" if on_path else ""
            if node_id in step_by_node:
                short_label = f"{step_by_node[node_id].step}. {short_label}"
            node_rows.append(
                {
                    "node_id": node_id,
                    "x": node.x,
                    "y": node.y,
                    "is_leaf": False,
                    "on_path": on_path,
                    "node_role": "Simpul keputusan",
                    "leaf_class_label": "",
                    "short_label": short_label,
                    "detail_title": question_full,
                    "patient_value": patient_val_txt,
                    "prop_text": prop_text,
                    "samples_text": samples_text,
                }
            )
    node_df = pd.DataFrame(node_rows)

    x_scale = alt.Scale(domain=[-0.6, max(layout.n_leaves - 0.4, 0.6)], nice=False)
    y_scale = alt.Scale(domain=[-0.6, max(layout.max_depth + 0.7, 1.0)], reverse=True, nice=False)

    tooltip_fields = [
        alt.Tooltip("node_role:N", title="Jenis simpul"),
        alt.Tooltip("detail_title:N", title="Isi"),
        alt.Tooltip("patient_value:N", title="Nilai pasien"),
        alt.Tooltip("prop_text:N", title="Proporsi kelas"),
    ]
    if show_sample_counts:
        tooltip_fields.append(alt.Tooltip("samples_text:N", title="Jumlah sampel"))

    base_edges = (
        alt.Chart(edge_df[edge_df["on_path"] == False])  # noqa: E712
        .mark_rule(color=NON_PATH_EDGE_COLOR, strokeWidth=1.2, opacity=0.45)
        .encode(
            x=alt.X("x1:Q", scale=x_scale, axis=None),
            y=alt.Y("y1:Q", scale=y_scale, axis=None),
            x2="x2:Q",
            y2="y2:Q",
        )
    )
    active_edges = (
        alt.Chart(edge_df[edge_df["on_path"] == True])  # noqa: E712
        .mark_rule(color=PATH_COLOR, strokeWidth=3.5, opacity=1.0)
        .encode(
            x=alt.X("x1:Q", scale=x_scale, axis=None),
            y=alt.Y("y1:Q", scale=y_scale, axis=None),
            x2="x2:Q",
            y2="y2:Q",
        )
    )

    internal_inactive = (
        alt.Chart(node_df[(node_df["is_leaf"] == False) & (node_df["on_path"] == False)])  # noqa: E712
        .mark_circle(color=NON_PATH_NODE_COLOR, size=65, opacity=0.45)
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            tooltip=tooltip_fields,
        )
    )

    leaf_color_scale = alt.Scale(
        domain=[CLASS_0_LABEL, CLASS_1_LABEL],
        range=[CLASS_0_COLOR, CLASS_1_COLOR],
    )

    leaf_inactive = (
        alt.Chart(node_df[(node_df["is_leaf"] == True) & (node_df["on_path"] == False)])  # noqa: E712
        .mark_circle(size=90, opacity=0.45)
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            color=alt.Color(
                "leaf_class_label:N",
                scale=leaf_color_scale,
                legend=alt.Legend(title="Keputusan daun", orient="bottom"),
            ),
            tooltip=tooltip_fields,
        )
    )

    internal_active = (
        alt.Chart(node_df[(node_df["is_leaf"] == False) & (node_df["on_path"] == True)])  # noqa: E712
        .mark_circle(
            color=PATH_COLOR,
            size=190,
            opacity=1.0,
            stroke=HIGHLIGHT_STROKE,
            strokeWidth=1.5,
        )
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            tooltip=tooltip_fields,
        )
    )

    leaf_active = (
        alt.Chart(node_df[(node_df["is_leaf"] == True) & (node_df["on_path"] == True)])  # noqa: E712
        .mark_circle(
            size=270,
            opacity=1.0,
            stroke=HIGHLIGHT_STROKE,
            strokeWidth=3.0,
        )
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            color=alt.Color(
                "leaf_class_label:N",
                scale=leaf_color_scale,
                legend=alt.Legend(title="Keputusan daun", orient="bottom"),
            ),
            tooltip=tooltip_fields,
        )
    )

    node_labels = (
        alt.Chart(node_df[(node_df["on_path"] == True) & (node_df["is_leaf"] == False)])  # noqa: E712
        .mark_text(dy=-14, fontSize=11, fontWeight="bold", color=HIGHLIGHT_STROKE)
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            text="short_label:N",
        )
    )

    leaf_labels = (
        alt.Chart(node_df[(node_df["on_path"] == True) & (node_df["is_leaf"] == True)])  # noqa: E712
        .mark_text(dy=18, fontSize=11, fontWeight="bold", color=HIGHLIGHT_STROKE)
        .encode(
            x=alt.X("x:Q", scale=x_scale, axis=None),
            y=alt.Y("y:Q", scale=y_scale, axis=None),
            text="short_label:N",
        )
    )

    edge_labels = (
        alt.Chart(edge_df[edge_df["on_path"] == True])  # noqa: E712
        .mark_text(dx=12, dy=-4, fontSize=11, fontWeight="bold", color=PATH_COLOR)
        .encode(
            x=alt.X("xm:Q", scale=x_scale, axis=None),
            y=alt.Y("ym:Q", scale=y_scale, axis=None),
            text="branch_label:N",
        )
    )

    chart = (
        alt.layer(
            base_edges,
            active_edges,
            internal_inactive,
            leaf_inactive,
            internal_active,
            leaf_active,
            node_labels,
            leaf_labels,
            edge_labels,
        )
        .properties(height=450, width="container")
        .add_params(
            alt.selection_interval(
                bind="scales",
                zoom="wheel![event.shiftKey]",
            )
        )
        .configure_view(strokeWidth=1, stroke="#D6D1C7", cornerRadius=8)
        .configure_axis(grid=False, domain=False, ticks=False, labels=False, title=None)
    )
    return chart
