import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="TP Road Safety - Data Quality & Medallion",
    page_icon="🚦",
    layout="wide",
)

BASE = Path(__file__).parent

# ----------------------------------------------------------------------------
# Data loading (cached)
# ----------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading source files...")
def load_raw():
    caract = pd.read_csv(BASE / "caract-2024.csv", sep=";", encoding="utf-8", low_memory=False)
    usagers = pd.read_csv(BASE / "usagers-2024.csv", sep=";", encoding="utf-8", low_memory=False)
    vehicules = pd.read_csv(BASE / "vehicules-2024.csv", sep=";", encoding="utf-8", low_memory=False)
    lieux = pd.read_csv(BASE / "lieux-2024.csv", sep=";", encoding="utf-8", low_memory=False)
    v2024 = pd.read_csv(BASE / "2024.csv", sep=";", encoding="utf-8", low_memory=False)
    return caract, usagers, vehicules, lieux, v2024


def to_float_fr(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")


ID_LIKE_COLS = ["Num_Acc", "id_usager", "id_vehicule", "Id_accident", "an_nais", "Année"]


def display_df(df):
    """Cast ID-like integer columns to string so Streamlit doesn't add thousand separators."""
    df = df.copy()
    for c in ID_LIKE_COLS:
        if c in df.columns:
            col = df[c]
            if pd.api.types.is_float_dtype(col):
                col = col.astype("Int64")
            df[c] = col.astype(str)
    return df


def show_full_width_image(path):
    """st.image's full-width kwarg was renamed across Streamlit versions; support both."""
    import inspect
    if "use_container_width" in inspect.signature(st.image).parameters:
        st.image(str(path), use_container_width=True)
    else:
        st.image(str(path), use_column_width=True)


@st.cache_data(show_spinner="Computing profiling stats...")
def compute_missing(_caract, _usagers, _vehicules, _lieux, _v2024):
    caract, usagers, vehicules, lieux, v2024 = _caract, _usagers, _vehicules, _lieux, _v2024

    def missing_report(df, name):
        n = len(df)
        rows = []
        for c in df.columns:
            nulls = df[c].isna().sum()
            rows.append({"file": name, "column": c, "n_missing": int(nulls), "pct_missing": round(nulls / n * 100, 2)})
        return pd.DataFrame(rows)

    return pd.concat(
        [
            missing_report(caract, "caract"),
            missing_report(usagers, "usagers"),
            missing_report(vehicules, "vehicules"),
            missing_report(lieux, "lieux"),
            missing_report(v2024, "2024 (vehicle-age)"),
        ],
        ignore_index=True,
    )


@st.cache_data(show_spinner="Detecting anomalies...")
def compute_quality(_caract, _usagers, _vehicules, _lieux, _v2024):
    caract, usagers, vehicules, lieux, v2024 = _caract, _usagers, _vehicules, _lieux, _v2024
    out = {}

    lat = to_float_fr(caract["lat"])
    lon = to_float_fr(caract["long"])
    overseas = caract["dep"].astype(str).str.startswith(("97", "98"))
    out["overseas_rows"] = int(overseas.sum())
    swap_mask = (caract["dep"].astype(str) == "2B") & (lat < 20)
    out["swapped_coords"] = int(swap_mask.sum())
    out["swapped_rows"] = caract.loc[swap_mask, ["Num_Acc", "dep"]].assign(lat=lat[swap_mask], long=lon[swap_mask])

    out["sexe_counts"] = usagers["sexe"].value_counts(dropna=False).sort_index()
    out["sexe_invalid"] = int((~usagers["sexe"].isin([1, 2])).sum())

    out["dup_full"] = {
        "caract": int(caract.duplicated().sum()),
        "usagers": int(usagers.duplicated().sum()),
        "vehicules": int(vehicules.duplicated().sum()),
        "lieux": int(lieux.duplicated().sum()),
        "2024.csv": int(v2024.duplicated().sum()),
    }
    out["dup_numveh"] = int(vehicules.duplicated(subset=["Num_Acc", "num_veh"], keep=False).sum())
    out["dup_numveh_rows"] = vehicules[vehicules.duplicated(subset=["Num_Acc", "num_veh"], keep=False)]
    out["dup_v2024"] = int(v2024.duplicated(subset=["Id_accident", "Lettre Conventionnelle Véhicule"]).sum())

    out["ref_integrity"] = {
        "usagers -> caract": int((~usagers["Num_Acc"].isin(caract["Num_Acc"])).sum()),
        "vehicules -> caract": int((~vehicules["Num_Acc"].isin(caract["Num_Acc"])).sum()),
        "lieux -> caract": int((~lieux["Num_Acc"].isin(caract["Num_Acc"])).sum()),
        "caract -> usagers": int((~caract["Num_Acc"].isin(usagers["Num_Acc"])).sum()),
        "caract -> vehicules": int((~caract["Num_Acc"].isin(vehicules["Num_Acc"])).sum()),
        "caract -> lieux": int((~caract["Num_Acc"].isin(lieux["Num_Acc"])).sum()),
    }

    ids_clean = v2024["Id_accident"].astype(str).str.replace(" ", "", regex=False).str.replace("\xa0", "", regex=False)
    out["v2024_overlap"] = len(set(ids_clean) & set(caract["Num_Acc"].astype(str)))
    out["v2024_id_len"] = sorted(ids_clean.str.len().unique().tolist())
    out["numacc_len"] = sorted(caract["Num_Acc"].astype(str).str.len().unique().tolist())

    sentinel_cols = ["trajet", "secu1", "secu2", "secu3", "locp", "etatp"]
    n = len(usagers)
    out["sentinel"] = pd.DataFrame(
        {
            "column": sentinel_cols,
            "n_sentinel_-1": [(usagers[c] == -1).sum() for c in sentinel_cols],
            "pct_sentinel": [round((usagers[c] == -1).sum() / n * 100, 1) for c in sentinel_cols],
        }
    )

    # lieux: multi-row-per-accident fan-out check
    row_counts = lieux["Num_Acc"].value_counts()
    out["lieux_multi_row_accidents"] = int((row_counts > 1).sum())
    out["lieux_max_rows_per_accident"] = int(row_counts.max())
    out["lieux_total_rows"] = len(lieux)
    out["lieux_unique_accidents"] = int(lieux["Num_Acc"].nunique())
    example_acc = row_counts[row_counts > 1].index[0]
    out["lieux_multi_row_example"] = lieux[lieux["Num_Acc"] == example_acc]

    # lieux: vma (speed limit) outliers
    vma = pd.to_numeric(lieux["vma"], errors="coerce")
    vma_outliers = (vma > 130) | (vma == 0)
    out["vma_outlier_count"] = int(vma_outliers.sum())
    out["vma_outlier_rows"] = lieux.loc[vma_outliers, ["Num_Acc", "vma"]]
    out["vma_sentinel"] = int((vma == -1).sum())

    # lieux: nbv (lane count) sentinel
    nbv = pd.to_numeric(lieux["nbv"], errors="coerce")
    out["nbv_sentinel"] = int((nbv == -1).sum())

    # usagers: age outliers
    age = 2024 - usagers["an_nais"]
    age_extreme = age > 100
    out["age_extreme_count"] = int(age_extreme.sum())
    out["age_extreme_rows"] = usagers.loc[age_extreme, ["Num_Acc", "catu", "an_nais"]].assign(age=age[age_extreme])

    veh_lookup = vehicules[["Num_Acc", "id_vehicule", "catv"]]
    drivers = usagers[usagers["catu"] == 1].merge(veh_lookup, on=["Num_Acc", "id_vehicule"], how="left")
    driver_age = 2024 - drivers["an_nais"]
    non_bicycle = ~drivers["catv"].isin([1, 60])  # exclude bicycle and non-motorized personal transport device
    young_motorized = drivers[(driver_age < 10) & non_bicycle].assign(age=driver_age[(driver_age < 10) & non_bicycle])
    out["young_motorized_driver_count"] = len(young_motorized)
    out["young_motorized_driver_rows"] = young_motorized[["Num_Acc", "an_nais", "age", "catv"]]

    return out


@st.cache_data(show_spinner="Building Silver / Gold tables...")
def build_silver_gold(_caract, _usagers, _vehicules, _lieux, _v2024):
    caract, usagers, vehicules, lieux, v2024 = _caract, _usagers, _vehicules, _lieux, _v2024
    silver_accidents = caract.copy()
    silver_accidents["lat"] = to_float_fr(silver_accidents["lat"])
    silver_accidents["long"] = to_float_fr(silver_accidents["long"])
    swap_mask = (silver_accidents["dep"].astype(str) == "2B") & (silver_accidents["lat"] < 20)
    silver_accidents.loc[swap_mask, ["lat", "long"]] = silver_accidents.loc[swap_mask, ["long", "lat"]].values

    dates = pd.to_datetime(dict(year=silver_accidents["an"], month=silver_accidents["mois"], day=silver_accidents["jour"]))
    silver_accidents["datetime"] = dates.astype(str) + " " + silver_accidents["hrmn"]
    silver_accidents["is_weekend"] = dates.dt.weekday >= 5
    hour = silver_accidents["hrmn"].str.slice(0, 2).astype(int)
    silver_accidents["time_of_day"] = pd.cut(
        hour, bins=[-1, 5, 10, 16, 20, 24], labels=["night", "morning", "midday", "afternoon", "evening"]
    )
    silver_accidents = silver_accidents.drop(columns=["adr"])

    silver_usagers = usagers.copy()
    silver_usagers["sexe_flag_invalid"] = ~silver_usagers["sexe"].isin([1, 2])
    silver_usagers["sexe"] = silver_usagers["sexe"].where(silver_usagers["sexe"].isin([1, 2]))
    silver_usagers["age"] = silver_usagers["an_nais"].rsub(2024)
    silver_usagers["has_secu2"] = silver_usagers["secu2"] != -1
    silver_usagers["has_secu3"] = silver_usagers["secu3"] != -1
    silver_usagers["is_pedestrian"] = silver_usagers["catu"] == 3
    severity_weight = {2: 4, 3: 3, 4: 2, 1: 1}
    silver_usagers["severity_weight"] = silver_usagers["grav"].map(severity_weight)
    severity_label = {2: "Killed", 3: "Hospitalized", 4: "Slightly injured", 1: "Unharmed"}
    silver_usagers["severity_label"] = silver_usagers["grav"].map(severity_label)

    accident_severity_index = silver_usagers.groupby("Num_Acc")["severity_weight"].max().rename("accident_severity_index")
    silver_accidents = silver_accidents.merge(accident_severity_index, on="Num_Acc", how="left")

    silver_vehicules = vehicules.drop_duplicates(subset=["Num_Acc", "id_vehicule"])

    # silver_lieux: drop exact duplicates, flag multi-segment accidents, flag vma outliers,
    # keep one representative row per accident to preserve the fact-table grain
    silver_lieux_all = lieux.drop_duplicates().copy()
    silver_lieux_all["nbv"] = pd.to_numeric(silver_lieux_all["nbv"], errors="coerce")
    silver_lieux_all["vma"] = pd.to_numeric(silver_lieux_all["vma"], errors="coerce")
    silver_lieux_all["vma_flag_invalid"] = (silver_lieux_all["vma"] > 130) | (silver_lieux_all["vma"] == 0)

    row_counts = silver_lieux_all["Num_Acc"].value_counts()
    multi_segment_accidents = set(row_counts[row_counts > 1].index)

    silver_lieux = silver_lieux_all.drop_duplicates(subset=["Num_Acc"], keep="first").copy()
    silver_lieux["has_multiple_road_segments"] = silver_lieux["Num_Acc"].isin(multi_segment_accidents)

    # silver_v2024_quarantine: 2024.csv uses an Id_accident scheme with 0% overlap with Num_Acc
    # (see Data Quality), so it cannot be safely joined. It is materialized here as an explicit
    # quarantine table (deduplicated, with a reconciled flag) instead of being silently joined or dropped.
    silver_v2024_quarantine = v2024.drop_duplicates(subset=["Id_accident", "Lettre Conventionnelle Véhicule"]).copy()
    silver_v2024_quarantine["Id_accident_clean"] = (
        silver_v2024_quarantine["Id_accident"].astype(str)
        .str.replace(" ", "", regex=False)
        .str.replace("\xa0", "", regex=False)
    )
    silver_v2024_quarantine["reconciled"] = silver_v2024_quarantine["Id_accident_clean"].isin(caract["Num_Acc"].astype(str))

    fact = silver_usagers.merge(
        silver_vehicules, on=["Num_Acc", "id_vehicule"], how="left", suffixes=("_usa", "_veh")
    ).merge(
        silver_accidents[
            ["Num_Acc", "dep", "com", "agg", "lum", "atm", "col", "int", "lat", "long", "is_weekend", "time_of_day", "accident_severity_index"]
        ],
        on="Num_Acc",
        how="left",
    ).merge(
        silver_lieux[["Num_Acc", "catr", "circ", "nbv", "prof", "plan", "surf", "infra", "situ", "vma", "has_multiple_road_segments"]],
        on="Num_Acc",
        how="left",
    )

    return silver_accidents, silver_usagers, silver_vehicules, silver_lieux, silver_v2024_quarantine, fact


# ----------------------------------------------------------------------------
# Load everything
# ----------------------------------------------------------------------------

caract, usagers, vehicules, lieux, v2024 = load_raw()
missing_all = compute_missing(caract, usagers, vehicules, lieux, v2024)
quality = compute_quality(caract, usagers, vehicules, lieux, v2024)
silver_accidents, silver_usagers, silver_vehicules, silver_lieux, silver_v2024_quarantine, fact = build_silver_gold(caract, usagers, vehicules, lieux, v2024)

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------

st.sidebar.title("🚦 Road Safety TP")
st.sidebar.caption("EFREI - Data Integration & Applications (ST2DLDI)")
st.sidebar.markdown(
    "Dataset: *French annual road traffic injury accident database* - "
    "[data.gouv.fr](https://www.data.gouv.fr/datasets/bases-de-donnees-annuelles-des-accidents-corporels-de-la-circulation-routiere-annees-de-2005-a-2024), year **2024**."
)
page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Overview",
        "🔍 Profiling (Part 1.A-B)",
        "⚠️ Data Quality (Part 1.C-D)",
        "🛠️ Silver Transformations (Part 2.A)",
        "⭐ Gold Model (Part 2.B)",
        "🏗️ Medallion Architecture (Part 2.C)",
        "📊 BI Dashboard (Final)",
    ],
)
st.sidebar.markdown("---")
st.sidebar.metric("Accidents", f"{len(caract):,}".replace(",", " "))
st.sidebar.metric("Persons", f"{len(usagers):,}".replace(",", " "))
st.sidebar.metric("Vehicles", f"{len(vehicules):,}".replace(",", " "))
st.sidebar.metric("Locations (lieux)", f"{len(lieux):,}".replace(",", " "))
st.sidebar.metric("Vehicle enrichment (2024.csv)", f"{len(v2024):,}".replace(",", " "))

# ----------------------------------------------------------------------------
# Page: Overview
# ----------------------------------------------------------------------------

if page == "🏠 Overview":
    st.title("🚦 Road Traffic Injury Accidents - France 2024")
    st.caption("Profiling, data quality, transformations, and Medallion modeling")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accidents", f"{len(caract):,}".replace(",", " "))
    c2.metric("Persons involved", f"{len(usagers):,}".replace(",", " "))
    c3.metric("Vehicles involved", f"{len(vehicules):,}".replace(",", " "))
    killed = (usagers["grav"] == 2).sum()
    c4.metric("Killed", f"{killed:,}".replace(",", " "), delta=f"{killed/len(usagers)*100:.1f}% of persons", delta_color="off")

    st.markdown("### Injury severity breakdown")
    grav_labels = {1: "Unharmed", 2: "Killed", 3: "Hospitalized", 4: "Slightly injured"}
    grav_counts = usagers["grav"].map(grav_labels).value_counts().reset_index()
    grav_counts.columns = ["Severity", "Count"]
    col1, col2 = st.columns([1, 1])
    with col1:
        fig = px.pie(grav_counts, names="Severity", values="Count", hole=0.45,
                     color="Severity",
                     color_discrete_map={"Unharmed": "#4CAF50", "Slightly injured": "#FFC107", "Hospitalized": "#FF7043", "Killed": "#B71C1C"})
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=340)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        top_dep = caract["dep"].value_counts().head(10).reset_index()
        top_dep.columns = ["Department", "Accident count"]
        top_dep["Department"] = top_dep["Department"].astype(str)
        fig2 = px.bar(top_dep, x="Accident count", y="Department", orientation="h", color="Accident count",
                      color_continuous_scale="Reds")
        fig2.update_layout(yaxis=dict(autorange="reversed", type="category"), margin=dict(t=10, b=10, l=10, r=10), height=340, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Top 10 departments by accident count")

    st.markdown("### Accidents by hour of day")
    hour = caract["hrmn"].str.slice(0, 2).astype(int)
    hour_counts = hour.value_counts().sort_index().reset_index()
    hour_counts.columns = ["Hour", "Accident count"]
    fig3 = px.bar(hour_counts, x="Hour", y="Accident count")
    fig3.update_traces(marker_color="#3E6B96")
    fig3.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=300)
    st.plotly_chart(fig3, use_container_width=True)

    st.info(
        "📁 5 raw sources: `caract-2024.csv` (accidents), `usagers-2024.csv` (persons), "
        "`vehicules-2024.csv` (vehicles), `lieux-2024.csv` (road/location characteristics), and "
        "`2024.csv` (auxiliary vehicle-age / CNIT register, **outside the standard BAAC schema** - "
        "see the Data Quality tab)."
    )

# ----------------------------------------------------------------------------
# Page: Profiling
# ----------------------------------------------------------------------------

elif page == "🔍 Profiling (Part 1.A-B)":
    st.title("🔍 Data Profiling")

    st.markdown("## A. Dataset Structure")
    file_choice = st.selectbox("Choose a file", ["caract", "usagers", "vehicules", "lieux", "2024 (vehicle-age)"])
    df_map = {"caract": caract, "usagers": usagers, "vehicules": vehicules, "lieux": lieux, "2024 (vehicle-age)": v2024}
    df = df_map[file_choice]

    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Rows", f"{len(df):,}".replace(",", " "))
        st.metric("Columns", len(df.columns))
        st.dataframe(df.dtypes.astype(str).rename("dtype"), use_container_width=True)
    with c2:
        st.markdown("**Preview of the first 5 rows**")
        st.dataframe(df.head().astype(str), use_container_width=True)

    semantic = {
        "caract": """
| Column | Meaning |
|---|---|
| `Num_Acc` | Unique accident identifier (primary key) |
| `jour`,`mois`,`an` | Date of the accident |
| `hrmn` | Time `HH:MM` |
| `lum` | Lighting conditions (1 daylight ... 5 night with public lighting on) |
| `dep`,`com` | INSEE department / commune code |
| `agg` | 1 = outside built-up area, 2 = inside built-up area |
| `int` | Intersection type |
| `atm` | Weather conditions |
| `col` | Collision type |
| `adr` | Postal address (free text, often missing) |
| `lat`,`long` | GPS coordinates (French format, decimal comma) |
""",
        "usagers": """
| Column | Meaning |
|---|---|
| `Num_Acc` | FK to accident |
| `id_usager`,`id_vehicule` | Unique person / vehicle identifiers |
| `num_veh` | Vehicle code within the accident (`A01`, `B01`, ...) |
| `place` | Seat position in the vehicle |
| `catu` | 1 driver, 2 passenger, 3 pedestrian |
| `grav` | 1 unharmed, 2 killed, 3 hospitalized, 4 slightly injured |
| `sexe` | 1 male, 2 female (no official code for "unknown") |
| `an_nais` | Year of birth |
| `trajet` | Trip purpose |
| `secu1/2/3` | Safety equipment (up to 3), `-1` = not applicable |
| `locp`,`actp`,`etatp` | Pedestrian position / action / state (`-1` if not a pedestrian) |
""",
        "vehicules": """
| Column | Meaning |
|---|---|
| `Num_Acc`,`id_vehicule`,`num_veh` | Keys |
| `senc` | Direction of traffic flow |
| `catv` | Vehicle category |
| `obs`,`obsm` | Fixed / moving obstacle struck |
| `choc` | Initial point of impact |
| `manv` | Maneuver prior to the accident |
| `motor` | Engine type |
| `occutc` | Number of occupants (public transport only, otherwise `NaN`) |
""",
        "lieux": """
| Column | Meaning |
|---|---|
| `Num_Acc` | FK to accident (not unique - see Data Quality) |
| `catr` | Road category (1 highway, 2 national, 3 departmental, 4 communal, ...) |
| `voie` | Road number / name |
| `v1`,`v2` | Numeric / alphanumeric index of the road number |
| `circ` | Traffic regime (1 one-way, 2 bidirectional, 3 separated carriageways, ...) |
| `nbv` | Number of traffic lanes |
| `vosp` | Reserved lane presence (bike path, bus lane, ...) |
| `prof` | Road profile (flat, slope, hilltop, valley bottom) |
| `pr`,`pr1` | Kilometer marker reference and distance to it |
| `plan` | Road layout (straight, left curve, right curve, S-curve) |
| `lartpc` | Width of the central reservation, if any |
| `larrout` | Width of the roadway |
| `surf` | Surface condition (normal, wet, snow, ice, ...) |
| `infra` | Infrastructure context (tunnel, bridge, interchange, roundabout, ...) |
| `situ` | Accident location relative to the road (on roadway, shoulder, sidewalk, ...) |
| `vma` | Maximum speed limit at the location (km/h) |
""",
        "2024 (vehicle-age)": """
| Column | Meaning |
|---|---|
| `Id_accident` | Accident identifier - **scheme incompatible with `Num_Acc`** (see Data Quality) |
| `Lettre Conventionnelle Véhicule` | Vehicle letter within the accident (A, B, ...) |
| `Année` | Year (constant, 2024) |
| `Lieu Admin Actuel - Territoire Nom` | Territory (Métropole / overseas) |
| `CNIT` | Vehicle type-approval code (used for make/model lookup) |
| `Catégorie véhicule` | Category label (VT, VU, PL, Moto, Cyclo, ...) |
| `Age véhicule` | Vehicle age (years) at the time of the accident |
""",
    }
    st.markdown("**Column semantics**")
    st.markdown(semantic[file_choice])

    st.markdown("## B. Missing Values and Completeness")
    m = missing_all[missing_all["file"] == file_choice]
    m = m.sort_values("pct_missing", ascending=False)
    fig = px.bar(m, x="pct_missing", y="column", orientation="h", text="pct_missing",
                 labels={"pct_missing": "% missing", "column": "Column"})
    fig.update_traces(marker_color="#B87333", texttemplate="%{text}%", textposition="outside")
    fig.update_layout(yaxis=dict(autorange="reversed"), height=max(300, 28 * len(m)), margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

    if file_choice == "usagers":
        st.markdown("**`-1` sentinel codes (not applicable) in `usagers`** - not to be confused with true missingness:")
        st.dataframe(quality["sentinel"], use_container_width=True, hide_index=True)
        st.caption(
            "`secu2/3` (no 2nd/3rd equipment) and `locp/etatp` (not a pedestrian, 92.5% of persons) are "
            "structurally `-1` - this is expected, not a quality defect."
        )

    if file_choice == "lieux":
        st.caption(
            f"`v2` (91.6%) and `lartpc` (99.95%) are structurally missing for most roads (secondary route "
            f"suffix and central-reservation width only apply to specific road types). `voie` (19%) is missing "
            f"mostly for unnamed rural sections. `nbv` also carries {quality['nbv_sentinel']} `-1` sentinel rows "
            f"(lane count unknown) and `vma` carries {quality['vma_sentinel']} `-1` sentinel rows (speed limit unknown)."
        )

    st.markdown("### Criticality summary")
    st.markdown(
        """
1. **`CNIT`** (24%, `2024.csv`) - blocks make/model enrichment for 1/4 of vehicles.
2. **`an_nais`** (2%, `usagers`) - excludes these persons from age-based analyses.
3. **`Age véhicule`** (6.4%, `2024.csv`) - limits fleet-age analysis.
4. **`occutc`** (99%, `vehicules`) - normal (public transport only), never impute with 0.
5. **`voie`** (19%, `lieux`) - limits precise road-name analyses, `lat`/`long` remain usable instead.
"""
    )

# ----------------------------------------------------------------------------
# Page: Data Quality
# ----------------------------------------------------------------------------

elif page == "⚠️ Data Quality (Part 1.C-D)":
    st.title("⚠️ Consistency & Validity Checks")

    st.markdown("## GPS Coordinates")
    lat = to_float_fr(caract["lat"])
    lon = to_float_fr(caract["long"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Lat range", f"{lat.min():.2f} to {lat.max():.2f}")
    c2.metric("Long range", f"{lon.min():.2f} to {lon.max():.2f}")
    c3.metric("Swapped coordinates detected", quality["swapped_coords"], help="dep='2B' with lat/long swapped")
    st.warning(
        f"**{quality['swapped_coords']} accidents** in Haute-Corse (`dep='2B'`) have their "
        "`lat`/`long` **swapped** (lat around 9.4, long around 42.7 instead of the reverse). A data-entry bug, fixed in Silver."
    )
    st.dataframe(display_df(quality["swapped_rows"]), use_container_width=True, hide_index=True)
    st.caption(f"{quality['overseas_rows']} overseas accidents (dep 97x/98x) fall outside the metropolitan bounding box but are legitimate.")

    st.markdown("## Categorical Anomalies - `sexe`")
    sc = quality["sexe_counts"].rename_axis("sexe").reset_index(name="count")
    sc["label"] = sc["sexe"].map({1: "Male", 2: "Female", -1: "Invalid code (-1)"})
    fig = px.bar(sc, x="label", y="count", color="label",
                 color_discrete_map={"Male": "#3E6B96", "Female": "#C9A227", "Invalid code (-1)": "#B71C1C"})
    fig.update_layout(showlegend=False, margin=dict(t=10, b=10), height=320, xaxis_title="", yaxis_title="Number of persons")
    st.plotly_chart(fig, use_container_width=True)
    st.error(f"**{quality['sexe_invalid']} rows ({quality['sexe_invalid']/len(usagers)*100:.1f}%)** carry `sexe = -1`, a code outside the official nomenclature (1 or 2 only).")

    st.markdown("## Duplicates")
    c1, c2, c3, c4, c5 = st.columns(5)
    for col, (name, val) in zip([c1, c2, c3, c4, c5], quality["dup_full"].items()):
        col.metric(f"Duplicates - {name}", val)
    st.markdown(
        f"- **`vehicules`**: {quality['dup_numveh']} rows share a duplicate `num_veh` within the same accident "
        "(non-unique key, risk of row fan-out when joining on `num_veh` instead of `id_vehicule`)."
    )
    st.dataframe(display_df(quality["dup_numveh_rows"]), use_container_width=True, hide_index=True)
    st.markdown(f"- **`2024.csv`**: {quality['dup_v2024']} duplicate on `(Id_accident, Lettre)`.")
    st.markdown(f"- **`lieux`**: {quality['dup_full']['lieux']} exact full-row duplicates.")

    st.markdown("## New Finding - `lieux` Grain Mismatch (Fan-out Risk)")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total lieux rows", f"{quality['lieux_total_rows']:,}".replace(",", " "))
    c2.metric("Unique accidents covered", f"{quality['lieux_unique_accidents']:,}".replace(",", " "))
    c3.metric("Accidents with multiple road segments", f"{quality['lieux_multi_row_accidents']:,}".replace(",", " "))
    st.warning(
        f"`lieux` has **{quality['lieux_total_rows']:,}** rows for only **{quality['lieux_unique_accidents']:,}** "
        f"distinct accidents (matching `caract` exactly, so referential integrity holds). But "
        f"**{quality['lieux_multi_row_accidents']:,} accidents** (about {quality['lieux_multi_row_accidents']/quality['lieux_unique_accidents']*100:.0f}%) "
        f"have more than one `lieux` row (up to {quality['lieux_max_rows_per_accident']} rows for a single accident) - "
        "one row per named road segment at the same intersection. Joining `lieux` to `caract` on `Num_Acc` "
        "without deduplication would silently inflate the fact table by roughly 29%.".replace(",", " ")
    )
    st.dataframe(display_df(quality["lieux_multi_row_example"]), use_container_width=True, hide_index=True)
    st.caption("Example: one accident recorded against 5 different named road segments at the same intersection.")

    st.markdown("## New Finding - `vma` (Speed Limit) Outliers")
    c1, c2 = st.columns(2)
    c1.metric("Implausible vma values (>130 km/h or =0)", quality["vma_outlier_count"])
    c2.metric("`vma` = -1 sentinel (unknown)", quality["vma_sentinel"])
    st.error(
        f"**{quality['vma_outlier_count']} rows** carry a speed limit that is physically impossible in France "
        "(values up to 900 km/h were found, versus a legal maximum of 130 km/h on the fastest motorways). "
        "These are data-entry errors, not real speed limits."
    )
    st.dataframe(display_df(quality["vma_outlier_rows"]), use_container_width=True, hide_index=True)

    st.markdown("## New Finding - Age Outliers")
    c1, c2 = st.columns(2)
    c1.metric("Persons older than 100", quality["age_extreme_count"])
    c2.metric("\"Drivers\" under 10 on a motorized vehicle", quality["young_motorized_driver_count"])
    st.warning(
        f"**{quality['age_extreme_count']} persons** are recorded as older than 100 (up to 110) - plausible for "
        "pedestrians or passengers, but worth a manual sanity check, especially the one recorded as a vehicle driver."
    )
    st.dataframe(display_df(quality["age_extreme_rows"]), use_container_width=True, hide_index=True)
    st.error(
        f"**{quality['young_motorized_driver_count']} persons** are coded as `catu = 1` (driver) with an age under 10 "
        "while driving a motorized vehicle (mostly `catv = 50`, motorized personal transport devices such as e-scooters) - "
        "physically implausible given the legal minimum age, and excluding bicycles/non-motorized scooters where a young "
        "\"driver\" is normal. Likely a birth-year data-entry error."
    )
    st.dataframe(display_df(quality["young_motorized_driver_rows"]), use_container_width=True, hide_index=True)

    st.markdown("## Referential Integrity")
    ri = pd.DataFrame(quality["ref_integrity"].items(), columns=["Relation", "Orphan rows"])
    st.dataframe(ri, use_container_width=True, hide_index=True)
    st.success("`caract`, `usagers`, `vehicules`, and `lieux` are **perfectly consistent** on `Num_Acc` - 0 orphan rows in either direction.")

    st.markdown("## ⛔ The Major Integration Issue: `2024.csv`")
    c1, c2, c3 = st.columns(3)
    c1.metric("`2024.csv` ID length", str(quality["v2024_id_len"]))
    c2.metric("`Num_Acc` length", str(quality["numacc_len"]))
    c3.metric("Overlap between the two ID spaces", quality["v2024_overlap"])
    st.error(
        "`2024.csv` uses a **completely different identifier scheme** (8-digit sequential) from "
        "`Num_Acc` (12-digit, year-prefixed) - **0% overlap**, even after stripping separators. "
        "This file **cannot be joined** directly to the core BAAC tables: it is the main integration "
        "obstacle in this dataset, handled with a **quarantine zone** in Silver (see Part 2)."
    )
    reconciled_n = int(silver_v2024_quarantine["reconciled"].sum())
    st.metric("Rows quarantined (unreconciled)", f"{len(silver_v2024_quarantine) - reconciled_n:,} / {len(silver_v2024_quarantine):,}".replace(",", " "))
    st.dataframe(
        display_df(silver_v2024_quarantine[["Id_accident", "Lettre Conventionnelle Véhicule", "CNIT", "Age véhicule", "reconciled"]].head(10)),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "The `silver_v2024_quarantine` table materializes this decision in code: every row is deduplicated "
        "and flagged with `reconciled` (True if `Id_accident` matches a real `Num_Acc`). As shown above, "
        "`reconciled` is `False` for the entire file, so none of it is joined into the Gold fact table."
    )

    st.markdown("## 📋 Quality Report - Summary")
    report = pd.DataFrame(
        [
            ["1", "Incompatible ID scheme (0% overlap)", "2024.csv vs BAAC", "83,730 rows unjoinable", "🔴 Critical"],
            ["2", "`lieux` grain mismatch (multi-row accidents)", "lieux", f"{quality['lieux_multi_row_accidents']:,} accidents affected", "🟠 High"],
            ["3", "`CNIT` missing", "2024.csv", "23.9%", "🟠 High"],
            ["4", "Invalid `sexe = -1`", "usagers", "1.9% (2,395 rows)", "🟠 High"],
            ["5", "Implausible `vma` values", "lieux", f"{quality['vma_outlier_count']} rows", "🟠 High"],
            ["6", "\"Drivers\" under 10 on a motorized vehicle", "usagers, vehicules", f"{quality['young_motorized_driver_count']} rows", "🟠 High"],
            ["7", "Swapped coordinates (dep 2B)", "caract", "3 rows", "🟡 Medium (high visual impact)"],
            ["8", "Duplicate `num_veh` within an accident", "vehicules", "1 accident / 2 rows", "🟡 Medium"],
            ["9", "`an_nais` missing", "usagers", "2.06%", "🟡 Medium"],
            ["10", "`Age véhicule` missing", "2024.csv", "6.44%", "🟡 Medium"],
            ["11", "Persons older than 100", "usagers", f"{quality['age_extreme_count']} rows", "🟡 Medium (plausible but extreme)"],
            ["12", "Structural `-1` sentinels", "usagers, lieux", "variable (expected)", "🟢 Low"],
            ["13", "`adr` / `voie` missing", "caract, lieux", "4.25% / 19%", "🟢 Low"],
            ["14", "Duplicate rows", "lieux, 2024.csv", "2 rows / 1 row", "🟢 Low"],
        ],
        columns=["#", "Issue", "File(s)", "Scope", "Severity"],
    )
    st.dataframe(report, use_container_width=True, hide_index=True)

    st.markdown("## Impact analysis")
    st.markdown(
        """
- **`2024.csv` unjoinable (#1)**: any enrichment relying on it (vehicle age, CNIT-based make/model) can only
  be attached at the Silver layer through a best-effort reconciliation, and must be flagged as lower-confidence -
  failing to do so would silently corrupt the Gold model with wrong vehicle-age joins.
- **`lieux` grain mismatch (#2)**: a naive `caract.merge(lieux, on="Num_Acc")` inflates the row count by about
  29% - every downstream count (accidents, severity totals) would be wrong unless `lieux` is deduplicated first.
- **Invalid `sexe = -1` (#4)**: if kept as-is, it would appear as a spurious third category in any sex-based
  chart or KPI instead of being excluded or flagged as unknown.
- **Implausible `vma` (#5)** and **age outliers (#6, #11)**: left untreated, they would distort averages
  (e.g. an average speed limit pulled up by a single 900 km/h entry) and could mislead a "speed limit vs.
  severity" analysis or a "driver age" KPI.
- **Swapped coordinates (#7)**, though only 3 rows, is exactly the kind of error that silently breaks a map
  visualization (points appearing in the wrong region) or a geospatial join to administrative boundaries -
  small volume, disproportionate visual/analytical impact.
- **Duplicate `num_veh` (#8)**: would silently duplicate person-level rows in the Gold fact table if joins are
  built on `(Num_Acc, num_veh)` instead of `id_vehicule`, inflating counts in any "involvement" metric.
- **Missing values (#9, #10, #13)** reduce the *usable* population for age/vehicle-age analyses without
  threatening the rest of the dataset, provided the nulls are preserved rather than imputed with a default
  (which would bias averages).
- **Structural `-1` sentinels (#12)** are not a defect, but treating them as numeric missing data would
  understate data completeness and could corrupt any statistic computed naively (e.g. `mean(secu2)`).
"""
    )

# ----------------------------------------------------------------------------
# Page: Silver Transformations
# ----------------------------------------------------------------------------

elif page == "🛠️ Silver Transformations (Part 2.A)":
    st.title("🛠️ Transformations - Silver Layer")

    st.markdown(
        """
| Category | Transformation | Justification |
|---|---|---|
| Standardization | `lat`/`long`: comma to dot, cast to float | Enables numeric / geospatial use |
| Standardization | Single `datetime` built from `an/mois/jour/hrmn` | One canonical timestamp field |
| Standardization | `-1` sentinels recoded as explicit booleans | Avoids confusion with a real numeric value |
| Cleaning | Fix swapped coordinates (dep 2B) | Removes the bug before any geospatial use |
| Cleaning | `sexe = -1` to `NULL` + `sexe_flag_invalid` flag | Stops polluting sex-based aggregates |
| Cleaning | Drop `adr` | Redundant with validated `lat`/`long` |
| Cleaning | Flag implausible `vma` values (>130 km/h or =0) | Keeps the raw value but prevents silent use in averages |
| Enrichment | `age`, `severity_weight`, `accident_severity_index` | Severity KPI for Gold/BI |
| Enrichment | `time_of_day`, `is_weekend` | Standard road-safety dimensions |
| Enrichment | `has_multiple_road_segments` flag on `lieux` | Preserves the multi-segment signal after deduplication |
| Deduplication | Drop the `2024.csv` and `lieux` exact duplicates | Removes the key duplicates found |
| Deduplication | Keep one `lieux` row per accident (first segment) | Restores the 1-row-per-accident grain, avoids fact-table fan-out |
| Deduplication | Join `usagers` and `vehicules` on `id_vehicule` (not `num_veh`) | Avoids fan-out from the duplicate `num_veh` |
| Documentation | Every rule above implemented as a named, testable function with before/after row counts shown live in this dashboard | Auditable pipeline - Bronze is never mutated in place, every Silver table can be traced back to the rule that produced it |
| Documentation | `reconciled` flag on `silver_v2024_quarantine`, `vma_flag_invalid` / `sexe_flag_invalid` / `has_multiple_road_segments` flags | Anomalies are recorded as columns, not silently dropped, so any consumer can see what was changed and why |
"""
    )

    st.markdown("### Preview - `silver_accidents`")
    st.dataframe(
        display_df(silver_accidents[["Num_Acc", "lat", "long", "datetime", "is_weekend", "time_of_day", "accident_severity_index"]].head(10)),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Preview - `silver_usagers`")
    st.dataframe(
        display_df(silver_usagers[["Num_Acc", "sexe", "sexe_flag_invalid", "age", "has_secu2", "severity_weight", "severity_label"]].head(10)),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Preview - `silver_lieux`")
    st.dataframe(
        display_df(silver_lieux[["Num_Acc", "catr", "nbv", "vma", "vma_flag_invalid", "has_multiple_road_segments"]].head(10)),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        f"Deduplicated to {len(silver_lieux):,} rows (one per accident, matching `caract`), down from "
        f"{quality['lieux_total_rows']:,} raw rows.".replace(",", " ")
    )

    st.markdown("### Preview - `silver_v2024_quarantine`")
    st.dataframe(
        display_df(silver_v2024_quarantine[["Id_accident", "Lettre Conventionnelle Véhicule", "CNIT", "Age véhicule", "reconciled"]].head(10)),
        use_container_width=True,
        hide_index=True,
    )
    reconciled_n = int(silver_v2024_quarantine["reconciled"].sum())
    st.caption(
        f"{len(silver_v2024_quarantine) - reconciled_n:,} / {len(silver_v2024_quarantine):,} rows quarantined "
        "(`reconciled = False`) because `Id_accident` cannot be matched to `Num_Acc`. This table is kept as an "
        "explicit, queryable artifact instead of being silently dropped or force-joined.".replace(",", " ")
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Age distribution (after cleaning)**")
        fig = px.histogram(silver_usagers.dropna(subset=["age"]), x="age", nbins=40)
        fig.update_traces(marker_color="#3E6B96")
        fig.update_layout(margin=dict(t=10, b=10), height=320)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.markdown("**Severity index per accident**")
        sev = silver_accidents["accident_severity_index"].map({1: "Unharmed", 2: "Slightly injured", 3: "Hospitalized", 4: "Killed"})
        fig2 = px.histogram(sev.dropna(), color=sev.dropna())
        fig2.update_layout(showlegend=False, margin=dict(t=10, b=10), height=320, xaxis_title="Max severity of the accident")
        st.plotly_chart(fig2, use_container_width=True)

# ----------------------------------------------------------------------------
# Page: Gold Model
# ----------------------------------------------------------------------------

elif page == "⭐ Gold Model (Part 2.B)":
    st.title("⭐ Modeling - Gold Layer")

    st.markdown(
        """
**Fact table: `FACT_ACCIDENT_INVOLVEMENT`** - grain = **1 person, 1 vehicle, 1 accident**.
Measures: `severity_weight`, `accident_severity_index`, `has_secu2`, `has_secu3`, involvement count.

**Dimensions:**
- `DIM_DATE` - day/month/year, `is_weekend`, `time_of_day`
- `DIM_LOCATION` - `dep`, `com`, `agg`, `lat`/`long` (corrected)
- `DIM_ACCIDENT_CONTEXT` - `lum`, `atm`, `col`, `int`
- `DIM_USAGER` - `catu`, `sexe` (cleaned), `age`, `trajet`, safety equipment
- `DIM_VEHICULE` - `catv`, `obs`, `obsm`, `choc`, `manv`, vehicle age (best-effort from `2024.csv`)
- `DIM_ROAD` - `catr`, `circ`, `nbv`, `prof`, `plan`, `surf`, `infra`, `situ`, `vma` (from deduplicated `lieux`)
"""
    )
    st.info(
        f"**Grain check**: `FACT_ACCIDENT_INVOLVEMENT` contains **{len(fact):,}** rows "
        f"for **{len(usagers):,}** persons - grain respected, no fan-out from `vehicules` or the deduplicated `lieux`.".replace(",", " ")
    )

    st.markdown("### Fact table preview")
    st.dataframe(
        display_df(fact[["Num_Acc", "id_usager", "catv", "severity_weight", "dep", "catr", "vma", "time_of_day", "accident_severity_index"]].head(10)),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("### Explore - filter the fact table")
    c1, c2 = st.columns(2)
    with c1:
        dep_filter = st.multiselect("Department(s)", sorted(fact["dep"].dropna().unique().tolist()))
    with c2:
        tod_filter = st.multiselect("Time of day", ["night", "morning", "midday", "afternoon", "evening"])

    filtered = fact.copy()
    if dep_filter:
        filtered = filtered[filtered["dep"].isin(dep_filter)]
    if tod_filter:
        filtered = filtered[filtered["time_of_day"].astype(str).isin(tod_filter)]

    st.metric("Filtered rows", f"{len(filtered):,}".replace(",", " "))
    st.dataframe(
        display_df(filtered[["Num_Acc", "id_usager", "catv", "severity_weight", "dep", "catr", "vma", "time_of_day"]].head(200)),
        use_container_width=True,
        hide_index=True,
    )

# ----------------------------------------------------------------------------
# Page: Medallion Architecture
# ----------------------------------------------------------------------------

elif page == "🏗️ Medallion Architecture (Part 2.C)":
    st.title("🏗️ Medallion Architecture")
    show_full_width_image(BASE / "medallion_architecture.png")

    st.markdown(
        """
- **Bronze** - the 5 raw files, ingested verbatim, with no transformation, with full audit trail.
- **Silver** - one cleaned/standardized/enriched table per source, at its natural grain; a
  **quarantine zone** holds rows that fail validation rules (e.g. unreconcilable `2024.csv` rows,
  extra `lieux` segments beyond the first per accident) instead of silently dropping them.
- **Gold** - the star schema (`FACT_ACCIDENT_INVOLVEMENT` + 6 dimensions, including `DIM_ROAD`).
- **BI** - road-safety dashboards, black-spot mapping, regulatory reporting (SDES).

### Justification of Design Choices
- **Person, vehicle, accident grain** rather than accident-only: road-safety KPIs
  (fatalities, injuries by profile, equipment effectiveness) are inherently person-level.
- **`-1` sentinels recoded as explicit flags**, not dropped: preserves the "not applicable" semantics.
- **`2024.csv` quarantined rather than force-joined**: avoids a silently wrong match.
- **`lieux` deduplicated to one row per accident**: preserves the fact-table grain while keeping the
  multi-segment signal as a flag rather than dropping the information entirely.
- **Fixes applied in Silver, not Bronze**: Bronze remains an immutable, replayable copy of the sources.
"""
    )

# ----------------------------------------------------------------------------
# Page: BI Dashboard (final consumption layer)
# ----------------------------------------------------------------------------

elif page == "📊 BI Dashboard (Final)":
    st.title("📊 BI Dashboard - Road Safety Consumption Layer")
    st.caption("Final BI layer, built directly on the Gold star schema (FACT_ACCIDENT_INVOLVEMENT + dimensions)")

    severity_order = ["Unharmed", "Slightly injured", "Hospitalized", "Killed"]
    severity_colors = {"Unharmed": "#4CAF50", "Slightly injured": "#FFC107", "Hospitalized": "#FF7043", "Killed": "#B71C1C"}

    st.markdown("### Filters")
    f1, f2, f3 = st.columns(3)
    with f1:
        bi_dep = st.multiselect("Department(s)", sorted(fact["dep"].dropna().unique().tolist()), key="bi_dep")
    with f2:
        bi_sev = st.multiselect("Severity", severity_order, key="bi_sev")
    with f3:
        bi_tod = st.multiselect("Time of day", ["night", "morning", "midday", "afternoon", "evening"], key="bi_tod")

    # person-grain view (for demographic / equipment charts)
    bi = fact.copy()
    if bi_dep:
        bi = bi[bi["dep"].isin(bi_dep)]
    if bi_sev:
        bi = bi[bi["severity_label"].isin(bi_sev)]
    if bi_tod:
        bi = bi[bi["time_of_day"].astype(str).isin(bi_tod)]

    # accident-grain view (for the map, department counts, and time heatmap - avoids over-counting)
    acc = silver_accidents.copy()
    acc["severity_label"] = acc["accident_severity_index"].map({1: "Unharmed", 2: "Slightly injured", 3: "Hospitalized", 4: "Killed"})
    if bi_dep:
        acc = acc[acc["dep"].isin(bi_dep)]
    if bi_sev:
        acc = acc[acc["severity_label"].isin(bi_sev)]
    if bi_tod:
        acc = acc[acc["time_of_day"].astype(str).isin(bi_tod)]

    st.markdown("### Key indicators")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Accidents", f"{acc['Num_Acc'].nunique():,}".replace(",", " "))
    k2.metric("Persons involved", f"{len(bi):,}".replace(",", " "))
    killed_n = (bi["severity_label"] == "Killed").sum()
    k3.metric("Killed", f"{killed_n:,}".replace(",", " "))
    injury_rate = (bi["severity_label"] != "Unharmed").sum() / len(bi) * 100 if len(bi) else 0
    k4.metric("Injury rate", f"{injury_rate:.1f}%")
    k5.metric("Avg. severity index", f"{acc['accident_severity_index'].mean():.2f}" if len(acc) else "n/a")

    st.markdown("### Accident map")
    map_df = acc.dropna(subset=["lat", "long"])
    if len(map_df) > 8000:
        map_df = map_df.sample(8000, random_state=42)
    if len(map_df):
        fig_map = px.scatter_mapbox(
            map_df, lat="lat", lon="long", color="severity_label",
            category_orders={"severity_label": severity_order},
            color_discrete_map=severity_colors,
            hover_data={"Num_Acc": True, "dep": True, "lat": False, "long": False},
            center={"lat": 46.6, "lon": 2.4}, zoom=4.4, height=560,
        )
        fig_map.update_layout(mapbox_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0),
                               legend=dict(title="Severity"))
        st.plotly_chart(fig_map, use_container_width=True)
        st.caption(f"{len(map_df):,} accidents plotted (sampled for performance if the filtered set exceeds 8,000).".replace(",", " "))
    else:
        st.info("No accidents match the current filters.")

    st.markdown("### Accidents by department and by age group")
    c1, c2 = st.columns(2)
    with c1:
        dep_counts = acc["dep"].astype(str).value_counts().head(15).reset_index()
        dep_counts.columns = ["Department", "Accidents"]
        fig = px.bar(dep_counts, x="Accidents", y="Department", orientation="h", color="Accidents",
                     color_continuous_scale="Reds")
        fig.update_layout(yaxis=dict(autorange="reversed", type="category"), margin=dict(t=10, b=10), height=380, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        age_bins = [-1, 17, 24, 34, 49, 64, 74, 130]
        age_labels = ["0-17", "18-24", "25-34", "35-49", "50-64", "65-74", "75+"]
        bi_age = bi.dropna(subset=["age"]).copy()
        bi_age["age_group"] = pd.cut(bi_age["age"], bins=age_bins, labels=age_labels)
        age_sev = bi_age.groupby(["age_group", "severity_label"], observed=True).size().reset_index(name="count")
        fig = px.bar(age_sev, x="age_group", y="count", color="severity_label", barmode="stack",
                     category_orders={"severity_label": severity_order, "age_group": age_labels},
                     color_discrete_map=severity_colors)
        fig.update_layout(margin=dict(t=10, b=10), height=380, xaxis_title="Age group", yaxis_title="Persons", legend_title="Severity")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### When do accidents happen")
    c1, c2 = st.columns(2)
    with c1:
        acc_time = acc.dropna(subset=["an", "mois", "jour", "hrmn"]).copy()
        weekday = pd.to_datetime(dict(year=acc_time["an"], month=acc_time["mois"], day=acc_time["jour"])).dt.day_name()
        hour = acc_time["hrmn"].str.slice(0, 2).astype(int)
        heat = pd.DataFrame({"weekday": weekday, "hour": hour}).value_counts().reset_index(name="count")
        weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        pivot = heat.pivot(index="weekday", columns="hour", values="count").reindex(weekday_order).fillna(0)
        fig = px.imshow(pivot, color_continuous_scale="Reds", aspect="auto",
                         labels=dict(x="Hour", y="Weekday", color="Accidents"))
        fig.update_layout(margin=dict(t=10, b=10), height=380)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Accident count by hour of day and day of week")
    with c2:
        catv_labels = {1: "Bicycle", 2: "Moped", 7: "Car", 10: "Van", 13: "Truck", 14: "Truck", 15: "Truck",
                       16: "Truck+trailer", 17: "Truck+trailer", 30: "Light motorcycle", 31: "Light motorcycle",
                       32: "Motorcycle", 33: "Motorcycle", 34: "Motorcycle", 41: "Light quad", 42: "Heavy quad",
                       43: "Heavy quad", 50: "Motorized scooter/EDP", 60: "Non-motorized scooter/EDP", 80: "Tram", 99: "Other"}
        catv_top = bi["catv"].map(catv_labels).fillna("Other").value_counts().head(9).reset_index()
        catv_top.columns = ["Vehicle category", "Count"]
        fig = px.pie(catv_top, names="Vehicle category", values="Count", hole=0.4)
        fig.update_layout(margin=dict(t=10, b=10), height=380)
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Vehicle categories involved (top 9)")

    st.markdown("### Road context and speed")
    c1, c2 = st.columns(2)
    with c1:
        catr_labels = {1: "Highway", 2: "National road", 3: "Departmental road", 4: "Communal road",
                       5: "Off public network", 6: "Parking lot", 7: "Urban metropolitan road", 9: "Other"}
        bi_catr = bi.dropna(subset=["catr"]).copy()
        bi_catr["road_category"] = bi_catr["catr"].map(catr_labels).fillna("Other")
        catr_sev = bi_catr.groupby(["road_category", "severity_label"], observed=True).size().reset_index(name="count")
        fig = px.bar(catr_sev, x="road_category", y="count", color="severity_label", barmode="stack",
                     category_orders={"severity_label": severity_order},
                     color_discrete_map=severity_colors)
        fig.update_layout(margin=dict(t=10, b=10), height=380, xaxis_title="Road category", yaxis_title="Persons", legend_title="Severity")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        bi_vma = bi.copy()
        bi_vma["vma"] = pd.to_numeric(bi_vma["vma"], errors="coerce")
        bi_vma = bi_vma[(bi_vma["vma"] > 0) & (bi_vma["vma"] <= 130)]  # drop -1/0 sentinels and implausible outliers
        speed_bins = [0, 30, 50, 70, 90, 110, 130]
        speed_labels = ["<=30", "31-50", "51-70", "71-90", "91-110", "111-130"]
        bi_vma["speed_limit"] = pd.cut(bi_vma["vma"], bins=speed_bins, labels=speed_labels)
        speed_sev = bi_vma.groupby(["speed_limit", "severity_label"], observed=True).size().reset_index(name="count")
        speed_sev["pct"] = speed_sev.groupby("speed_limit", observed=True)["count"].transform(lambda s: s / s.sum() * 100)
        fig = px.bar(speed_sev, x="speed_limit", y="pct", color="severity_label", barmode="stack",
                     category_orders={"severity_label": severity_order, "speed_limit": speed_labels},
                     color_discrete_map=severity_colors)
        fig.update_layout(margin=dict(t=10, b=10), height=380, xaxis_title="Speed limit (km/h)", yaxis_title="% of persons", legend_title="Severity")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Severity share by posted speed limit (implausible vma values excluded)")

    st.markdown("### Demographics and safety equipment")
    c1, c2 = st.columns(2)
    with c1:
        bi_sex = bi[bi["sexe"].isin([1, 2])].copy()
        bi_sex["sex"] = bi_sex["sexe"].map({1: "Male", 2: "Female"})
        sex_sev = bi_sex.groupby(["sex", "severity_label"], observed=True).size().reset_index(name="count")
        fig = px.bar(sex_sev, x="sex", y="count", color="severity_label", barmode="stack",
                     category_orders={"severity_label": severity_order},
                     color_discrete_map=severity_colors)
        fig.update_layout(margin=dict(t=10, b=10), height=380, xaxis_title="", yaxis_title="Persons", legend_title="Severity")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        bi["equipment"] = bi["has_secu2"].map({True: "2+ safety items", False: "0-1 safety item"})
        eq_sev = bi.groupby(["equipment", "severity_label"], observed=True).size().reset_index(name="count")
        eq_sev["pct"] = eq_sev.groupby("equipment", observed=True)["count"].transform(lambda s: s / s.sum() * 100)
        fig = px.bar(eq_sev, x="equipment", y="pct", color="severity_label", barmode="stack",
                     category_orders={"severity_label": severity_order},
                     color_discrete_map=severity_colors)
        fig.update_layout(margin=dict(t=10, b=10), height=380, xaxis_title="", yaxis_title="% of persons", legend_title="Severity")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Severity share by number of safety items recorded (helmet, seatbelt, etc.)")
