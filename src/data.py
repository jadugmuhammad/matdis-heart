from dataclasses import dataclass
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

SEED = 42
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "heart.csv"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    label: str
    input_kind: str
    help_text: str
    step: float | None = None
    option_labels: dict[int, str] | None = None


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        name="age",
        label="Usia (tahun)",
        input_kind="numeric",
        step=1,
        help_text="Usia pasien dalam tahun.",
    ),
    FeatureSpec(
        name="sex",
        label="Jenis kelamin",
        input_kind="categorical",
        option_labels={0: "0 (Perempuan)", 1: "1 (Laki-laki)"},
        help_text=(
            "Asumsi konvensi dataset UCI: 1 laki-laki, 0 perempuan. "
            "Arti kode ini tidak tertulis di dokumentasi dataset."
        ),
    ),
    FeatureSpec(
        name="cp",
        label="Tipe nyeri dada",
        input_kind="categorical",
        option_labels={0: "Tipe 0", 1: "Tipe 1", 2: "Tipe 2", 3: "Tipe 3"},
        help_text="Tipe nyeri dada (0 sampai 3). Arti tiap tipe tidak dirinci di dokumentasi dataset.",
    ),
    FeatureSpec(
        name="trestbps",
        label="Tekanan darah istirahat (mm Hg)",
        input_kind="numeric",
        step=1,
        help_text="Tekanan darah saat istirahat dalam mm Hg.",
    ),
    FeatureSpec(
        name="chol",
        label="Kolesterol serum (mg/dl)",
        input_kind="numeric",
        step=1,
        help_text="Kadar kolesterol serum dalam mg/dl.",
    ),
    FeatureSpec(
        name="fbs",
        label="Gula darah puasa > 120 mg/dl",
        input_kind="categorical",
        option_labels={0: "0 (Tidak)", 1: "1 (Ya)"},
        help_text="Apakah kadar gula darah puasa melebihi 120 mg/dl (0 tidak, 1 ya).",
    ),
    FeatureSpec(
        name="restecg",
        label="Hasil EKG istirahat",
        input_kind="categorical",
        option_labels={0: "Kode 0", 1: "Kode 1", 2: "Kode 2"},
        help_text="Hasil elektrokardiogram istirahat (kode 0, 1, 2; arti kode tidak dijelaskan di dokumentasi).",
    ),
    FeatureSpec(
        name="thalach",
        label="Detak jantung maksimum",
        input_kind="numeric",
        step=1,
        help_text="Detak jantung maksimum yang dicapai saat uji latih.",
    ),
    FeatureSpec(
        name="exang",
        label="Angina akibat olahraga",
        input_kind="categorical",
        option_labels={0: "0 (Tidak)", 1: "1 (Ya)"},
        help_text="Apakah muncul nyeri dada akibat olahraga (0 tidak, 1 ya).",
    ),
    FeatureSpec(
        name="oldpeak",
        label="Depresi ST (oldpeak)",
        input_kind="numeric",
        step=0.1,
        help_text="Penurunan segmen ST akibat olahraga relatif terhadap kondisi istirahat.",
    ),
    FeatureSpec(
        name="slope",
        label="Kemiringan segmen ST",
        input_kind="categorical",
        option_labels={0: "Kode 0", 1: "Kode 1", 2: "Kode 2"},
        help_text="Kemiringan segmen ST saat olahraga puncak (kode 0, 1, 2; arti kode tidak dijelaskan di dokumentasi).",
    ),
    FeatureSpec(
        name="ca",
        label="Jumlah pembuluh utama (fluoroskopi)",
        input_kind="numeric",
        step=1,
        help_text=(
            "Jumlah pembuluh darah utama yang terwarnai pada fluoroskopi "
            "(data memuat nilai 0 sampai 4; dokumentasi menyebut 0 sampai 3)."
        ),
    ),
    FeatureSpec(
        name="thal",
        label="Hasil tes thalassemia",
        input_kind="categorical",
        option_labels={
            0: "0 (Normal)",
            1: "1 (Cacat tetap)",
            2: "2 (Cacat reversibel)",
            3: "Kode 3",
        },
        help_text="Hasil tes thalassemia: 0 normal, 1 cacat tetap, 2 cacat reversibel. Kode 3 tidak terdokumentasi.",
    ),
)

FEATURE_LABELS: dict[str, str] = {spec.name: spec.label for spec in FEATURE_SPECS}
FEATURE_SPEC_BY_NAME: dict[str, FeatureSpec] = {spec.name: spec for spec in FEATURE_SPECS}


def format_int(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def format_decimal(value: float, decimals: int = 2, trim_zeros: bool = False) -> str:
    formatted = f"{float(value):.{decimals}f}"
    if trim_zeros and "." in formatted:
        formatted = formatted.rstrip("0").rstrip(".")
    return formatted.replace(".", ",")


def format_percent(ratio: float, decimals: int = 2) -> str:
    return f"{format_decimal(ratio * 100.0, decimals=decimals)}%"


def format_feature_value(feature_name: str, value: float | int) -> str:
    spec = FEATURE_SPEC_BY_NAME.get(feature_name)
    if spec is not None and spec.input_kind == "categorical":
        int_val = int(value)
        if spec.option_labels and int_val in spec.option_labels:
            return spec.option_labels[int_val]
        return f"Kode {int_val}"
    if feature_name == "oldpeak":
        return format_decimal(float(value), decimals=1)
    return str(int(round(float(value))))


def load_data(path: Path = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def compute_feature_bounds(df: pd.DataFrame) -> dict[str, dict]:
    """Compute runtime widget limits from full data and default values from deduplicated rows."""
    dedup_df = df.drop_duplicates()
    bounds: dict[str, dict] = {}
    for spec in FEATURE_SPECS:
        col = df[spec.name]
        dedup_col = dedup_df[spec.name]
        if spec.input_kind == "categorical":
            options = [int(v) for v in sorted(col.unique().tolist())]
            mode_val = int(dedup_col.mode().iloc[0])
            bounds[spec.name] = {
                "options": options,
                "default": mode_val,
            }
        elif spec.name == "oldpeak":
            bounds[spec.name] = {
                "min": float(col.min()),
                "max": float(col.max()),
                "default": round(float(dedup_col.median()), 1),
            }
        else:
            bounds[spec.name] = {
                "min": int(col.min()),
                "max": int(col.max()),
                "default": int(round(float(dedup_col.median()))),
            }
    return bounds


def build_split(df: pd.DataFrame, drop_duplicates: bool):
    # Deduplicate before splitting so identical rows do not leak across train and test.
    if drop_duplicates:
        df = df.drop_duplicates()
    X = df.drop(columns="target")
    y = df["target"]
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


def oversample(X_train: pd.DataFrame, y_train: pd.Series):
    # Oversample only training rows so test evaluation remains untouched.
    return SMOTE(random_state=SEED).fit_resample(X_train, y_train)
