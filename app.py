import pandas as pd
import streamlit as st

from src.data import (
    DATA_PATH,
    FEATURE_LABELS,
    FEATURE_SPECS,
    compute_feature_bounds,
    format_decimal,
    format_int,
    format_percent,
    load_data,
)
from src.diagram import tree_chart
from src.models import SCENARIO_LOOKUP, ScenarioResult, explain_path, forest_votes, get_scenarios

st.set_page_config(
    page_title="Simulasi prediksi penyakit jantung",
    layout="wide",
)

st.markdown(
    """
    <style>
    .decision-card {
        padding: 1rem 1.25rem;
        border-radius: 8px;
        border: 1.5px solid #D6D1C7;
        background-color: #FFFFFF;
        margin-bottom: 0.75rem;
    }
    .decision-card--positive {
        border-color: #FECACA;
        background-color: #FEF2F2;
    }
    .decision-card--negative {
        border-color: #A7F3D0;
        background-color: #ECFDF5;
    }
    .decision-card__eyebrow {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #6B7280;
        margin: 0 0 0.25rem 0;
    }
    .decision-card--positive .decision-card__eyebrow { color: #991B1B; }
    .decision-card--negative .decision-card__eyebrow { color: #065F46; }
    .decision-card__title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #1F242B;
        margin: 0;
        line-height: 1.4;
    }
    .disclaimer-text {
        font-size: 0.85rem;
        color: #6B7280;
        margin: 0 0 1.5rem 0;
        font-style: italic;
    }
    .section-label {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #6B7280;
        margin: 0 0 0.5rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_raw_data() -> pd.DataFrame:
    return load_data()


@st.cache_resource
def load_scenarios() -> dict[str, ScenarioResult]:
    return get_scenarios(get_raw_data())


def _build_path_table(path_info, show_sample_counts: bool) -> pd.DataFrame:
    rows = [
        {
            "Langkah": str(step.step),
            "Pertanyaan": step.question,
            "Nilai pasien": step.patient_value_display,
            "Jawaban": step.answer,
        }
        for step in path_info.steps
    ]

    leaf = path_info.leaf
    prop_text = (
        f"Proporsi kelas 0: {format_percent(leaf.class_0_prop, 1)} | "
        f"kelas 1: {format_percent(leaf.class_1_prop, 1)}"
    )
    if show_sample_counts:
        leaf_summary = f"Sampel latih: {format_int(leaf.n_samples)} | {prop_text}"
    else:
        leaf_summary = prop_text

    rows.append(
        {
            "Langkah": "Daun",
            "Pertanyaan": leaf_summary,
            "Nilai pasien": "-",
            "Jawaban": f"Kelas {leaf.predicted_class}",
        }
    )
    return pd.DataFrame(rows)


def _render_sidebar(
    raw_df: pd.DataFrame,
    scenarios: dict[str, ScenarioResult],
    feature_names: list[str],
) -> tuple[pd.DataFrame, str, ScenarioResult]:
    bounds = compute_feature_bounds(raw_df)
    patient_values: dict[str, float | int] = {}

    with st.sidebar:
        st.markdown("### Model")
        model_family = st.radio(
            "Keluarga model",
            options=["Decision Tree", "Random Forest"],
            index=0,
            label_visibility="collapsed",
        )

        with st.expander("Pengaturan model", expanded=False):
            preprocessing = st.selectbox(
                "Praproses data",
                options=["Hapus duplikat", "Hapus duplikat + SMOTE", "Data mentah"],
                index=0,
            )

        scenario_id = SCENARIO_LOOKUP[(model_family, preprocessing)]
        scenario = scenarios[scenario_id]

        if not scenario.spec.drop_duplicates:
            test_count = len(scenario.X_test)
            seen_ratio = scenario.seen_in_train / test_count if test_count else 0.0
            st.warning(
                f"{format_int(scenario.seen_in_train)} dari {format_int(test_count)} "
                f"baris uji ({format_percent(seen_ratio, 1)}) punya salinan persis di data latih. "
                "Akurasi model ini mencerminkan hafalan, bukan kemampuan pada pasien baru."
            )

        st.divider()
        st.markdown("### Parameter pasien")
        for spec in FEATURE_SPECS:
            info = bounds[spec.name]
            if spec.input_kind == "categorical":
                options = info["options"]
                default_idx = options.index(info["default"])
                labels = spec.option_labels or {}
                patient_values[spec.name] = st.selectbox(
                    spec.label,
                    options=options,
                    index=default_idx,
                    format_func=lambda val, m=labels: m.get(val, f"Kode {val}"),
                    help=spec.help_text,
                )
            elif spec.name == "oldpeak":
                patient_values[spec.name] = st.number_input(
                    spec.label,
                    min_value=float(info["min"]),
                    max_value=float(info["max"]),
                    value=float(info["default"]),
                    step=float(spec.step or 0.1),
                    format="%.1f",
                    help=spec.help_text,
                )
            else:
                patient_values[spec.name] = st.number_input(
                    spec.label,
                    min_value=int(info["min"]),
                    max_value=int(info["max"]),
                    value=int(info["default"]),
                    step=int(spec.step or 1),
                    format="%d",
                    help=spec.help_text,
                )

    patient_df = pd.DataFrame([patient_values], columns=feature_names)
    return patient_df, model_family, scenario


def main() -> None:
    if not DATA_PATH.exists():
        st.error(
            f"Berkas dataset tidak ditemukan di {DATA_PATH}. "
            "Pastikan berkas data/heart.csv tersedia sebelum menjalankan aplikasi."
        )
        st.stop()

    raw_df = get_raw_data()
    scenarios = load_scenarios()
    feature_names = [col for col in raw_df.columns if col != "target"]

    patient_df, model_family, scenario = _render_sidebar(raw_df, scenarios, feature_names)

    st.title("Simulasi prediksi penyakit jantung")

    prediction = int(scenario.model.predict(patient_df)[0])
    if prediction == 1:
        card_class = "decision-card decision-card--positive"
        eyebrow = "Hasil prediksi"
        decision_text = "Terindikasi penyakit jantung"
    else:
        card_class = "decision-card decision-card--negative"
        eyebrow = "Hasil prediksi"
        decision_text = "Tidak terindikasi penyakit jantung"

    st.markdown(
        f'<div class="{card_class}" role="status" aria-live="polite">'
        f'<p class="decision-card__eyebrow">{eyebrow}</p>'
        f'<p class="decision-card__title">{decision_text}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="disclaimer-text">'
        "Aplikasi ini proyek pembelajaran. Hasilnya bukan diagnosis medis dan tidak menggantikan pemeriksaan dokter."
        "</p>",
        unsafe_allow_html=True,
    )

    st.subheader("Bagaimana model memutuskan")

    if model_family == "Decision Tree":
        path_info = explain_path(
            scenario.model,
            patient_df,
            feature_labels=FEATURE_LABELS,
            feature_names=scenario.feature_names,
        )
        st.write(
            f"Pohon mengajukan {len(path_info.steps)} pertanyaan sebelum sampai pada keputusan."
        )
        chart = tree_chart(
            scenario.model,
            patient_df,
            FEATURE_LABELS,
            path_info=path_info,
            show_sample_counts=True,
        )
        st.altair_chart(chart, width="stretch")
        st.caption(
            "Shift\u00a0+\u00a0gulir untuk memperbesar · seret untuk menggeser · arahkan kursor ke simpul untuk rinciannya."
        )
        st.dataframe(
            _build_path_table(path_info, show_sample_counts=True),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Ya = cabang kiri, Tidak = cabang kanan. "
            "Daun pohon yang tumbuh penuh hampir selalu berisi satu kelas, "
            "sehingga proporsi di daun bukan ukuran keyakinan model."
        )
    else:
        votes = forest_votes(scenario.model, patient_df)
        n_trees = len(scenario.model.estimators_)

        col_votes, col_proba = st.columns(2)
        with col_votes:
            st.metric(
                label=f"Suara dari {n_trees} pohon",
                value=f"{votes['votes_class_1']} terindikasi · {votes['votes_class_0']} tidak",
            )
        with col_proba:
            st.metric(
                label="Probabilitas rata-rata (kelas 1)",
                value=format_percent(votes["mean_proba_class_1"], 2),
            )

        st.caption(
            "Keputusan akhir diambil dari rata-rata probabilitas seluruh pohon, "
            "bukan suara terbanyak. Pada pohon yang tumbuh penuh keduanya hampir selalu sama."
        )

        st.write("---")

        tree_preds = votes["tree_predictions"]
        tree_number = st.selectbox(
            "Pohon ke-",
            options=range(1, n_trees + 1),
            index=0,
            format_func=lambda n: (
                f"Pohon {n}"
            ),
        )
        selected_tree = scenario.model.estimators_[tree_number - 1]
        tree_path = explain_path(
            selected_tree,
            patient_df,
            feature_labels=FEATURE_LABELS,
            feature_names=scenario.feature_names,
        )
        st.write(
            f"Pohon ke-{tree_number} memberi suara kelas {tree_path.predicted_class} "
            f"setelah {len(tree_path.steps)} pertanyaan."
        )
        chart = tree_chart(
            selected_tree,
            patient_df,
            FEATURE_LABELS,
            path_info=tree_path,
            show_sample_counts=False,
        )
        st.altair_chart(chart, width="stretch")
        st.caption(
            "Shift\u00a0+\u00a0gulir untuk memperbesar · seret untuk menggeser · arahkan kursor ke simpul untuk rinciannya."
        )
        st.dataframe(
            _build_path_table(tree_path, show_sample_counts=False),
            width="stretch",
            hide_index=True,
        )
        st.caption("Ya = cabang kiri, Tidak = cabang kanan.")

    total_rows = len(raw_df)
    dedup_rows = len(raw_df.drop_duplicates())
    duplicate_rows = total_rows - dedup_rows
    test_rows = len(scenario.X_test)
    train_rows = len(scenario.X_train)
    single_flip_shift = (1.0 / test_rows) * 100.0 if test_rows else 0.0

    with st.expander("Tentang model ini", expanded=False):
        st.write(f"Skenario: {scenario.spec.label}.")
        st.write(f"Akurasi pada data uji: {format_percent(scenario.accuracy, 2)}.")
        st.write(
            f"Data latih {format_int(train_rows)} baris, data uji {format_int(test_rows)} baris."
        )
        if scenario.oob_score is not None:
            st.write(f"Skor OOB: {format_decimal(scenario.oob_score, 4)}.")
        st.write(
            f"Dengan {format_int(test_rows)} baris uji, satu prediksi yang berubah "
            f"menggeser akurasi sekitar {format_decimal(single_flip_shift, 2)} poin persentase."
        )
        st.write(
            f"Dataset asli berisi {format_int(total_rows)} baris. "
            f"{format_int(duplicate_rows)} di antaranya duplikat, menyisakan {format_int(dedup_rows)} baris unik."
        )


if __name__ == "__main__":
    main()
