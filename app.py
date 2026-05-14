"""
=============================================================================
PROYECTO 5 — Índice de Bienestar Territorial y Segmentación Regional
Estadística Espacial + Machine Learning Clásico | 2026-1
=============================================================================
Datos reales DANE 2025:
  · anex-PMultidimensional-Departamental-2025.xlsx  → IPM, Analfabetismo, NBI proxy
  · anex-ECV-2025.xlsx                              → Agua, Internet, Educación

Cartografía:
  · COL_adm/COL_adm1.shp  → Polígonos departamentales (nivel ADM1)
    Se usa COL_adm1 porque tiene exactamente 33 departamentos, que es la
    granularidad de los datos DANE utilizados. COL_adm0 es solo el contorno
    nacional (1 polígono) y COL_adm2 son municipios (~1100), demasiado
    granular para los indicadores departamentales disponibles.

Correr:
    streamlit run dashboard_bienestar_st.py
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import json
import unicodedata
import re

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import libpysal
from libpysal.weights import Queen
import esda

import plotly.express as px
import plotly.graph_objects as go

import streamlit as st

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURACIÓN DE PÁGINA
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bienestar Territorial · Colombia",
    page_icon="🗺️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700;900&display=swap');
html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }
[data-testid="stMetricValue"] { font-size: 2rem !important; font-weight: 900 !important; }
[data-testid="stMetricLabel"] { font-size: 0.75rem !important; letter-spacing: 1px; text-transform: uppercase; }
.block-container { padding-top: 1.5rem; }
div[data-testid="stSidebarNav"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTES
# ─────────────────────────────────────────────────────────────────────────────
N_CLUSTERS = 4

COLORES_CLUSTER = {
    "🟢 Alto bienestar":       "#2ecc71",
    "🟡 Bienestar medio-alto":  "#f1c40f",
    "🟠 Bienestar medio-bajo":  "#e67e22",
    "🔴 Bajo bienestar":        "#e74c3c",
    "⚫ Grupo 5":               "#7f8c8d",
    "🟣 Grupo 6":               "#9b59b6",
}
COLORES_LISA = {
    "HH": "#d73027", "LL": "#4575b4",
    "LH": "#abd9e9", "HL": "#fdae61", "NS": "#bbbbbb",
}

# ─────────────────────────────────────────────────────────────────────────────
# NORMALIZACIÓN DE NOMBRES PARA EL JOIN SHAPEFILE ↔ DANE
# ─────────────────────────────────────────────────────────────────────────────
def _strip_accents(s: str) -> str:
    """Elimina tildes y diacríticos."""
    nfkd = unicodedata.normalize("NFKD", s)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def _clean_name(s: str) -> str:
    """Lowercase sin tildes, sin puntuación extra, espacios simples."""
    s = str(s).strip()
    s = _strip_accents(s)
    s = re.sub(r"[^\w\s]", "", s)       # quita puntuación
    s = re.sub(r"\s+", " ", s).lower()  # espacios simples, minúsculas
    return s


def _norm_dane(s: str) -> str:
    """
    Normaliza nombres de departamentos en los datos DANE para que coincidan
    con los del shapefile (también pasados por _clean_name).
    """
    s = str(s).strip()
    fixes = {
        "Bogotá":          "Bogotá D.C.",
        "Valle":           "Valle del Cauca",
        "Norte Santander": "Norte de Santander",
    }
    return fixes.get(s, s)


# ─────────────────────────────────────────────────────────────────────────────
# CARGA DEL SHAPEFILE COL_adm1
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def cargar_shapefile():
    """
    Carga COL_adm1.shp (33 departamentos de Colombia).
    Devuelve un GeoDataFrame con columna 'depto_key' normalizada para el join.
    """
    base     = os.path.dirname(os.path.abspath(__file__))
    shp_path = os.path.join(base, "COL_adm", "COL_adm1.shp")
    gdf      = gpd.read_file(shp_path)

    # El campo con el nombre departamental suele llamarse NAME_1 en GADM
    name_col = next((c for c in gdf.columns if c.upper() in ("NAME_1", "NOMBRE", "DPTO_CNMBR")), None)
    if name_col is None:
        raise ValueError(
            f"No se encontró columna de nombres en el shapefile. "
            f"Columnas disponibles: {list(gdf.columns)}"
        )
    gdf = gdf.rename(columns={name_col: "nombre_shp"})
    gdf["depto_key"] = gdf["nombre_shp"].apply(_clean_name)

    # Proyectamos a WGS84 si no lo está
    if gdf.crs is None or gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)

    return gdf


# ─────────────────────────────────────────────────────────────────────────────
# CARGA DE DATOS REALES DESDE XLSX
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def cargar_datos():
    """
    Carga y fusiona indicadores reales de los archivos DANE 2025.
    Fuentes:
      · IPM 2025         → anex-PMultidimensional-Departamental-2025.xlsx
      · Analfabetismo    → anex-PMultidimensional-Departamental-2025.xlsx
      · NBI (proxy)      → anex-PMultidimensional-Departamental-2025.xlsx
      · Cobertura agua   → anex-ECV-2025.xlsx (Cuadro 5)
      · Internet hogares → anex-ECV-2025.xlsx (Cuadro 9)
      · Asistencia escolar → anex-ECV-2025.xlsx (Cuadro 30)
    """
    base     = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base, "data")
    ipm_path = os.path.join(data_dir, "anex-PMultidimensional-Departamental-2025.xlsx")
    ecv_path = os.path.join(data_dir, "anex-ECV-2025.xlsx")

    # ── 1. IPM 2025 ──────────────────────────────────────────────────────────
    raw_ipm = pd.read_excel(ipm_path, sheet_name="IPM_Departamentos", header=None)
    ipm_df  = raw_ipm.iloc[13:46, [0, 22]].copy()
    ipm_df.columns = ["departamento", "ipm"]
    ipm_df = ipm_df.dropna(subset=["departamento"])
    ipm_df["ipm"] = pd.to_numeric(ipm_df["ipm"], errors="coerce")
    ipm_df["departamento"] = ipm_df["departamento"].apply(_norm_dane)

    # ── 2. Analfabetismo + NBI proxy ─────────────────────────────────────────
    raw_ind = pd.read_excel(ipm_path, sheet_name="IPM_Indicadores_Departamento ", header=None)
    ind = raw_ind.iloc[12:].copy()
    ind.columns = list(range(ind.shape[1]))
    ind[0] = ind[0].ffill()
    ind = ind[ind[1].notna() & (ind[1] != "Variable")]
    ind[23] = pd.to_numeric(ind[23], errors="coerce")
    ind["departamento"] = ind[0].apply(_norm_dane)

    analf_df = (ind[ind[1] == "Analfabetismo"][["departamento", 23]]
                .rename(columns={23: "analfabetismo"}))
    nbi_df   = (ind[ind[1] == "Sin acceso a fuente de agua mejorada"][["departamento", 23]]
                .rename(columns={23: "nbi"}))

    # ── 3. Cobertura acueducto ───────────────────────────────────────────────
    c5 = pd.read_excel(ecv_path, sheet_name="Cuadro 5", header=None)
    m5 = c5[0].notna() & (c5[1] == "Total")
    agua_df = (c5.loc[m5, [0, 26]]
               .rename(columns={0: "departamento", 26: "cobertura_agua"})
               .query("departamento not in ['Departamento','Total nacional']"))
    agua_df["cobertura_agua"] = pd.to_numeric(agua_df["cobertura_agua"], errors="coerce")
    agua_df["departamento"] = agua_df["departamento"].apply(_norm_dane)

    # ── 4. Internet hogares ──────────────────────────────────────────────────
    c9 = pd.read_excel(ecv_path, sheet_name="Cuadro 9", header=None)
    m9 = c9[0].notna() & (c9[1] == "Total")
    internet_df = (c9.loc[m9, [0, 11]]
                   .rename(columns={0: "departamento", 11: "internet_hogares"})
                   .query("departamento not in ['Departamento','Total nacional']"))
    internet_df["internet_hogares"] = pd.to_numeric(internet_df["internet_hogares"], errors="coerce")
    internet_df["departamento"] = internet_df["departamento"].apply(_norm_dane)

    # ── 5. Asistencia escolar ────────────────────────────────────────────────
    c30 = pd.read_excel(ecv_path, sheet_name="Cuadro 30", header=None)
    m30 = c30[0].notna() & (c30[1] == "Total")
    educ_df = (c30.loc[m30, [0, 11]]
               .rename(columns={0: "departamento", 11: "cobertura_educacion"})
               .query("departamento not in ['Departamento','Total nacional']"))
    educ_df["cobertura_educacion"] = pd.to_numeric(educ_df["cobertura_educacion"], errors="coerce")
    educ_df["departamento"] = educ_df["departamento"].apply(_norm_dane)

    # ── 6. Fusión ─────────────────────────────────────────────────────────────
    df = (ipm_df
          .merge(agua_df,     on="departamento", how="outer")
          .merge(internet_df, on="departamento", how="outer")
          .merge(educ_df,     on="departamento", how="outer")
          .merge(analf_df,    on="departamento", how="outer")
          .merge(nbi_df,      on="departamento", how="outer"))

    # Clave de join normalizada
    df["depto_key"] = df["departamento"].apply(_clean_name)
    return df.reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# FUSIÓN DATOS + SHAPEFILE
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def fusionar_geo(df: pd.DataFrame, _gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Une el DataFrame de indicadores con el GeoDataFrame del shapefile.
    Usa 'depto_key' (nombre limpio/normalizado) como llave de unión para
    evitar problemas de tildes o mayúsculas entre GADM y DANE.
    """
    merged = _gdf.merge(df, on="depto_key", how="left")
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# ANÁLISIS PRINCIPAL
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def analizar(n_clusters: int, k_vecinos: int):
    df  = cargar_datos()
    gdf = cargar_shapefile()

    vars_pos = ["cobertura_agua", "cobertura_educacion", "internet_hogares"]
    vars_neg = ["ipm", "analfabetismo", "nbi"]
    todas    = vars_pos + vars_neg

    X = df[todas].copy()
    for v in vars_neg:
        X[v] = 100 - X[v]

    scaler   = StandardScaler()
    Xs       = scaler.fit_transform(X)
    pca_full = PCA().fit(Xs)
    pca2     = PCA(n_components=2).fit(Xs)
    coords   = pca2.transform(Xs)
    pca1     = PCA(n_components=1).fit(Xs)
    raw      = pca1.transform(Xs).flatten()
    indice   = (raw - raw.min()) / (raw.max() - raw.min()) * 100

    sil = {k: silhouette_score(Xs, KMeans(k, random_state=42, n_init=10).fit_predict(Xs))
           for k in range(2, 8)}

    km     = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(Xs)
    medias = pd.Series(indice).groupby(labels).mean().sort_values(ascending=False)
    rank_map = {c: i for i, c in enumerate(medias.index)}
    nombres  = {
        0: "🟢 Alto bienestar",
        1: "🟡 Bienestar medio-alto",
        2: "🟠 Bienestar medio-bajo",
        3: "🔴 Bajo bienestar",
        4: "⚫ Grupo 5",
        5: "🟣 Grupo 6",
    }
    cluster_r = np.array([rank_map[c] for c in labels])
    cluster_n = np.array([nombres[c] for c in cluster_r])

    # ── Pesos espaciales con Queen usando el shapefile ────────────────────────
    # Primero fusionamos para que el orden de filas sea consistente con gdf
    geo_merged = fusionar_geo(df, gdf).copy()

    # Rellenamos NaN con medias para no romper la matriz de pesos
    for v in todas:
        geo_merged[v] = geo_merged[v].fillna(geo_merged[v].mean())

    # Índice reordenado según el orden del GeoDataFrame fusionado
    # (puede diferir del orden original de df si el join reordena filas)
    key_order   = geo_merged["depto_key"].tolist()
    df_indexed  = df.set_index("depto_key")
    indice_geo  = np.array([
        indice[df_indexed.index.get_loc(k)] if k in df_indexed.index else np.nan
        for k in key_order
    ])
    cluster_n_geo = np.array([
        cluster_n[df_indexed.index.get_loc(k)] if k in df_indexed.index else "NS"
        for k in key_order
    ])

    # Pesos Queen (adyacencia de polígonos) — más apropiados con shapefiles
    w = Queen.from_dataframe(geo_merged, silence_warnings=True)
    w.transform = "R"

    # Moran global
    valid_mask = ~np.isnan(indice_geo)
    indice_fill = np.where(valid_mask, indice_geo, np.nanmean(indice_geo))

    moran     = esda.Moran(indice_fill, w)
    moran_loc = esda.Moran_Local(indice_fill, w)
    quad_map  = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
    lisa_lbl  = [
        quad_map.get(moran_loc.q[i], "NS") if moran_loc.p_sim[i] < 0.05 else "NS"
        for i in range(len(geo_merged))
    ]
    lag_y = libpysal.weights.spatial_lag.lag_spatial(w, indice_fill)

    geo_merged["indice"]     = np.round(indice_geo, 2)
    geo_merged["cluster_n"]  = cluster_n_geo
    geo_merged["pca1"]       = np.array([
        coords[df_indexed.index.get_loc(k), 0] if k in df_indexed.index else np.nan
        for k in key_order
    ])
    geo_merged["pca2"]       = np.array([
        coords[df_indexed.index.get_loc(k), 1] if k in df_indexed.index else np.nan
        for k in key_order
    ])
    geo_merged["lisa"]       = lisa_lbl
    geo_merged["ranking"]    = pd.Series(indice_geo).rank(ascending=False).astype("Int64").values
    geo_merged["lag_indice"] = np.round(lag_y, 2)

    # GeoJSON para Plotly choropleth
    geojson = json.loads(geo_merged.to_json())

    loadings = pd.DataFrame(
        pca2.components_.T, index=todas, columns=["PC1", "PC2"]
    )

    return {
        "df":        geo_merged,
        "geojson":   geojson,
        "ve":        pca_full.explained_variance_ratio_,
        "sil":       sil,
        "moran_I":   moran.I,
        "moran_p":   moran.p_sim,
        "loadings":  loadings,
        "todas":     todas,
        "indice":    indice_fill,
    }


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS DE LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
BG   = "rgba(0,0,0,0)"
PLOT = "#111827"
FONT = dict(color="white", family="Space Grotesk, sans-serif")

GEO_STYLE = dict(
    showland=True,    landcolor="#f0ede6",
    showocean=True,   oceancolor="#cce5f5",
    showcoastlines=True, coastlinecolor="#999",
    showcountries=True,  countrycolor="#bbb",
    showrivers=True,     rivercolor="#a8d5ea",
    center={"lat": 4.5, "lon": -74.3},
    lataxis_range=[-5, 14],
    lonaxis_range=[-82, -65],
    scope="south america",
    projection_type="mercator",
)


def base_layout(title=""):
    return dict(
        title=dict(text=title, font=dict(size=15, color="white")),
        paper_bgcolor=BG, plot_bgcolor=PLOT,
        font=FONT, margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0.3)", bordercolor="#444", borderwidth=1),
    )


# ─────────────────────────────────────────────────────────────────────────────
# FIGURAS — usan choropleth_mapbox (polígonos reales del shapefile)
# ─────────────────────────────────────────────────────────────────────────────

def _choropleth_base(geojson, df, color_col, color_scale, title,
                     hover_data=None, category_orders=None,
                     color_discrete_map=None, labels=None):
    """
    Genera un mapa coroplético usando los polígonos del shapefile (GeoJSON).
    Cada feature del GeoJSON tiene el índice numérico como 'id'.
    """
    df = df.copy()
    df["_fid"] = df.index.astype(str)
    for feat in geojson["features"]:
        feat["id"] = str(feat.get("id", feat["properties"].get("id", "")))

    if color_discrete_map is not None:
        fig = px.choropleth_mapbox(
            df, geojson=geojson, locations="_fid",
            color=color_col,
            color_discrete_map=color_discrete_map,
            category_orders=category_orders or {},
            hover_name="departamento",
            hover_data=hover_data or {},
            mapbox_style="carto-darkmatter",
            center={"lat": 4.5, "lon": -74.3},
            zoom=4.2, opacity=0.85,
            labels=labels or {},
        )
    else:
        fig = px.choropleth_mapbox(
            df, geojson=geojson, locations="_fid",
            color=color_col,
            color_continuous_scale=color_scale,
            hover_name="departamento",
            hover_data=hover_data or {},
            mapbox_style="carto-darkmatter",
            center={"lat": 4.5, "lon": -74.3},
            zoom=4.2, opacity=0.85,
            labels=labels or {},
        )

    # ── FIX: margin se aplica en llamada separada para evitar
    #         conflicto con el margin que ya incluye base_layout()
    fig.update_layout(
        **base_layout(title),
        height=480,
        coloraxis_colorbar=dict(tickfont=dict(color="white"), title=""),
    )
    fig.update_layout(margin=dict(l=0, r=0, t=50, b=0))
    return fig


def fig_indice(df, geojson):
    return _choropleth_base(
        geojson, df,
        color_col="indice",
        color_scale="RdYlGn",
        title="Índice de Bienestar Territorial — Mapa Coroplético",
        hover_data={"indice": ":.1f", "ranking": True, "cluster_n": True},
        labels={"indice": "Índice (0–100)", "cluster_n": "Grupo"},
    )


def fig_clusters(df, geojson, n_clusters):
    return _choropleth_base(
        geojson, df,
        color_col="cluster_n",
        color_scale=None,
        title=f"Segmentación Regional K-means (k={n_clusters}) — Shapefile ADM1",
        color_discrete_map=COLORES_CLUSTER,
        category_orders={"cluster_n": list(COLORES_CLUSTER.keys())},
        hover_data={"indice": ":.1f", "cluster_n": True},
    )


def fig_lisa(df, geojson):
    return _choropleth_base(
        geojson, df,
        color_col="lisa",
        color_scale=None,
        title="LISA — Clusters Espaciales Locales (Pesos Queen, polígonos ADM1)",
        color_discrete_map=COLORES_LISA,
        category_orders={"lisa": ["HH", "HL", "LH", "LL", "NS"]},
        hover_data={"lisa": True, "indice": ":.1f"},
    )


def fig_moran(res):
    df    = res["df"]
    y     = res["indice"]
    lag_y = df["lag_indice"].values
    m     = np.polyfit(y, lag_y, 1)
    xr    = np.linspace(y.min(), y.max(), 60)

    fig = go.Figure()
    for cl, color in COLORES_CLUSTER.items():
        mask = df["cluster_n"] == cl
        if not mask.any():
            continue
        fig.add_trace(go.Scatter(
            x=y[mask], y=lag_y[mask],
            mode="markers+text", name=cl,
            text=df.loc[mask, "departamento"],
            textposition="top center",
            textfont=dict(size=8, color="rgba(255,255,255,0.65)"),
            marker=dict(color=color, size=9, line=dict(width=1, color="white")),
        ))
    fig.add_trace(go.Scatter(
        x=xr, y=np.polyval(m, xr), mode="lines",
        name=f"I = {res['moran_I']:.4f}",
        line=dict(color="#ff6b6b", width=2, dash="dash"),
    ))
    fig.add_hline(y=float(np.mean(lag_y)), line=dict(color="#555", dash="dot", width=1))
    fig.add_vline(x=float(np.mean(y)),     line=dict(color="#555", dash="dot", width=1))
    fig.update_layout(
        **base_layout(f"Diagrama de Moran  |  I = {res['moran_I']:.4f}  (p = {res['moran_p']:.4f})"),
        xaxis_title="Índice de Bienestar",
        yaxis_title="Rezago Espacial (Queen)",
        height=420,
    )
    return fig


def fig_biplot(res):
    df       = res["df"]
    loadings = res["loadings"]
    v1, v2   = res["ve"][0], res["ve"][1]
    etiquetas = {
        "ipm":                "IPM (inv.)",
        "cobertura_agua":     "Agua",
        "analfabetismo":      "Analfa. (inv.)",
        "internet_hogares":   "Internet",
        "cobertura_educacion":"Educación",
        "nbi":                "Sin-agua (inv.)",
    }
    fig = go.Figure()
    for cl, color in COLORES_CLUSTER.items():
        mask = df["cluster_n"] == cl
        if not mask.any():
            continue
        fig.add_trace(go.Scatter(
            x=df.loc[mask, "pca1"], y=df.loc[mask, "pca2"],
            mode="markers+text", name=cl,
            text=df.loc[mask, "departamento"],
            textposition="top center",
            textfont=dict(size=8, color="rgba(255,255,255,0.6)"),
            marker=dict(color=color, size=9, line=dict(width=1, color="white")),
        ))
    scale = 2.8
    for var, row in loadings.iterrows():
        x0, y0 = row["PC1"] * scale, row["PC2"] * scale
        fig.add_annotation(ax=0, ay=0, x=x0, y=y0,
                           xref="x", yref="y", axref="x", ayref="y",
                           arrowhead=3, arrowwidth=1.5, arrowcolor="#ffd700")
        fig.add_annotation(x=x0 * 1.12, y=y0 * 1.12,
                           text=etiquetas.get(var, var),
                           showarrow=False, font=dict(size=9, color="#ffd700"))
    fig.update_layout(
        **base_layout(f"Biplot PCA  |  PC1 ({v1:.1%}) + PC2 ({v2:.1%})"),
        xaxis_title=f"PC1 ({v1:.1%})",
        yaxis_title=f"PC2 ({v2:.1%})",
        height=480,
    )
    return fig


def fig_varianza(res):
    ve = res["ve"][:6]
    n  = len(ve)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f"PC{i+1}" for i in range(n)], y=ve * 100,
        marker_color=["#e74c3c" if i == 0 else "#4a90d9" for i in range(n)],
        text=[f"{v:.1f}%" for v in ve * 100], textposition="outside",
        textfont=dict(color="white"), name="Varianza",
    ))
    fig.add_trace(go.Scatter(
        x=[f"PC{i+1}" for i in range(n)], y=np.cumsum(ve * 100),
        mode="lines+markers", name="Acumulado",
        line=dict(color="#f1c40f", width=2), yaxis="y2",
    ))
    fig.update_layout(
        **base_layout("Varianza Explicada por Componente"),
        yaxis=dict(title="Varianza (%)", gridcolor="#333"),
        yaxis2=dict(title="Acum. (%)", overlaying="y", side="right",
                    range=[0, 115], showgrid=False, tickfont=dict(color="#f1c40f")),
        xaxis=dict(gridcolor="#333"), height=380,
    )
    return fig


def fig_silhouette(res, sel):
    sil = res["sil"]
    ks  = list(sil.keys())
    vs  = list(sil.values())
    fig = go.Figure(go.Bar(
        x=ks, y=vs,
        marker_color=["#e74c3c" if k == sel else "#4a90d9" for k in ks],
        text=[f"{v:.3f}" for v in vs], textposition="outside",
        textfont=dict(color="white"),
    ))
    fig.update_layout(
        **base_layout(f"Silhouette Score (k={sel} seleccionado)"),
        xaxis=dict(title="k", tickmode="linear", gridcolor="#333"),
        yaxis=dict(title="Score", gridcolor="#333"), height=340,
    )
    return fig


def fig_radar(df, n_clusters):
    vars_r = ["cobertura_agua", "cobertura_educacion", "internet_hogares",
              "ipm", "analfabetismo", "nbi"]
    lbls   = ["Agua", "Educación", "Internet", "Sin IPM", "Sin Analfa.", "Sin NBI"]
    fig    = go.Figure()
    for cl, color in list(COLORES_CLUSTER.items())[:n_clusters]:
        mask = df["cluster_n"] == cl
        if not mask.any():
            continue
        vals = []
        for v in vars_r:
            mn, mx, med = df[v].min(), df[v].max(), df.loc[mask, v].mean()
            norm = (med - mn) / (mx - mn + 1e-9) * 100
            vals.append(round(100 - norm if v in ["ipm", "analfabetismo", "nbi"] else norm, 1))
        vals.append(vals[0])
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=lbls + [lbls[0]], fill="toself",
            name=cl, line_color=color, opacity=0.8,
        ))
    fig.update_layout(
        **base_layout("Perfil Multidimensional por Grupo"),
        polar=dict(
            bgcolor="#111827",
            radialaxis=dict(visible=True, range=[0, 100],
                            tickfont=dict(color="#aaa"), gridcolor="#333"),
            angularaxis=dict(tickfont=dict(color="white"), gridcolor="#333"),
        ),
        height=420,
    )
    return fig


def fig_ranking(df):
    ds = df.sort_values("indice", ascending=True)

    fig = go.Figure(go.Bar(
        x=ds["indice"], y=ds["departamento"], orientation="h",
        marker=dict(color=[COLORES_CLUSTER.get(c, "#888") for c in ds["cluster_n"]],
                    line=dict(width=0.4, color="#222")),
        text=ds["indice"].round(1), textposition="outside",
        textfont=dict(size=10, color="white"),
    ))

    layout = base_layout("Ranking Departamental — Índice de Bienestar")
    layout["margin"] = dict(l=170, r=60, t=50, b=30)
    layout["height"] = 820

    fig.update_layout(**layout)

    return fig


def fig_heatmap(df):
    vars_show = ["ipm", "cobertura_agua", "analfabetismo",
                 "internet_hogares", "cobertura_educacion", "nbi"]
    lbls      = ["IPM (%)", "Agua (%)", "Analfa. (%)", "Internet (%)", "Educación (%)", "Sin agua (%)"]
    ds        = df.sort_values("indice", ascending=False)
    z         = ds[vars_show].values.T
    z_n = (z - z.min(axis=1, keepdims=True)) / (
           z.max(axis=1, keepdims=True) - z.min(axis=1, keepdims=True) + 1e-9)
    fig = go.Figure(go.Heatmap(
        z=z_n, x=ds["departamento"].tolist(), y=lbls,
        colorscale="RdYlGn", showscale=True,
        text=np.round(z, 1), texttemplate="%{text}",
        textfont=dict(size=8),
    ))
    fig.update_layout(
        **base_layout("Heatmap de Indicadores (normalizado por variable)"),
        xaxis=dict(tickangle=-45, tickfont=dict(size=9)),
        yaxis=dict(tickfont=dict(size=11)), height=340,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Parámetros")
    st.markdown("---")

    n_clusters_sel = st.slider(
        "Número de clusters (k)", min_value=2, max_value=6,
        value=N_CLUSTERS, step=1,
        help="Modifica el número de grupos K-means",
    )

    k_moran = st.slider(
        "Vecinos Queen para pesos espaciales", min_value=2, max_value=8,
        value=4, step=1,
        help="Parámetro informativo; los pesos Queen usan adyacencia de polígonos",
    )

    st.markdown("---")
    st.markdown("### 🗺️ Cartografía")
    st.markdown("""
**Fuente:** GADM — `COL_adm1.shp`  
**Nivel:** Departamental (ADM1)  
**Unidades:** 33 departamentos  
**Motivo:** Coincide exactamente con la granularidad de los datos DANE 2025.  
`COL_adm0` = país entero · `COL_adm2` = municipios (~1100 unidades)
    """)

    st.markdown("---")
    st.markdown("### 📚 Variables del índice")
    vars_display = {
        "cobertura_agua":     "💧 Cobertura acueducto — ECV 2025 (Cuadro 5)",
        "cobertura_educacion":"📚 Asistencia escolar 6-21 años — ECV 2025 (Cuadro 30)",
        "internet_hogares":   "🌐 Hogares con internet — ECV 2025 (Cuadro 9)",
        "ipm":                "📉 IPM 2025 (invertido) — IPM Departamentos",
        "analfabetismo":      "📉 Analfabetismo 2025 (inv.) — IPM Indicadores",
        "nbi":                "📉 Sin agua mejorada (inv.) — IPM Indicadores",
    }
    for v, lbl in vars_display.items():
        st.markdown(f"- {lbl}")

    st.markdown("---")
    st.markdown("### 🗂️ Fuentes DANE 2025")
    st.markdown("""
- `anex-PMultidimensional-Departamental-2025.xlsx`  
  IPM, Analfabetismo, Sin agua mejorada  
- `anex-ECV-2025.xlsx`  
  Acueducto, Internet, Asistencia escolar  
    """)
    st.markdown("---")
    st.caption("Estadística Espacial + ML  |  2026-1")


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="padding:0 0 8px 0">
  <span style="font-size:11px;letter-spacing:3px;color:#4a90d9;font-weight:700">
    PROYECTO 5 · ESTADÍSTICA ESPACIAL + ML · SHAPEFILE COL_adm1
  </span>
  <h1 style="font-size:2.2rem;font-weight:900;color:white;margin:4px 0 2px 0">
    Índice de Bienestar Territorial
  </h1>
  <p style="color:#888;font-size:13px;margin:0">
    33 departamentos de Colombia · Datos reales DANE 2025 · PCA + K-means + Moran (Queen) · Polígonos ADM1
  </p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# CARGA Y ANÁLISIS
# ─────────────────────────────────────────────────────────────────────────────
with st.spinner("⚙️ Cargando shapefile COL_adm1, datos DANE 2025 y ejecutando análisis espacial..."):
    res     = analizar(n_clusters_sel, k_moran)
    df      = res["df"]
    geojson = res["geojson"]

# ─────────────────────────────────────────────────────────────────────────────
# KPIs
# ─────────────────────────────────────────────────────────────────────────────
top_dep = df.loc[df["ranking"] == 1, "departamento"].values[0] if (df["ranking"] == 1).any() else "—"
bot_dep = df.loc[df["ranking"] == df["ranking"].max(), "departamento"].values[0]
n_hh    = (df["lisa"] == "HH").sum()
n_ll    = (df["lisa"] == "LL").sum()
sig     = "✅ Sig." if res["moran_p"] < 0.05 else "⚠️ No sig."

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("🔵 Moran I",           f"{res['moran_I']:.4f}", sig)
c2.metric("📈 p-valor",           f"{res['moran_p']:.4f}", "Autocorrelación espacial")
c3.metric("🏆 Mayor bienestar",   top_dep, "Ranking #1")
c4.metric("⚠️ Menor bienestar",   bot_dep, f"Ranking #{int(df['ranking'].max())}")
c5.metric("🔴 HH / 🔵 LL",       f"{n_hh} / {n_ll}", "LISA p < 0.05")

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🗺️ Mapas Territoriales",
    "📊 Análisis PCA",
    "🔵 Clustering",
    "🔗 Autocorrelación Espacial",
    "🏆 Ranking",
    "📋 Datos",
])

# ── TAB 1: Mapas ─────────────────────────────────────────────────────────────
with tab1:
    st.info(
        "🗺️ **Mapas coropléticos sobre polígonos reales** del shapefile `COL_adm1.shp` (GADM). "
        "Los colores cubren el área exacta de cada departamento en lugar de puntos."
    )
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(fig_indice(df, geojson), use_container_width=True)
        st.caption("Gradiente RdYlGn sobre polígonos ADM1. Verde = mayor bienestar, rojo = menor.")
    with col2:
        st.plotly_chart(fig_clusters(df, geojson, n_clusters_sel), use_container_width=True)
        st.caption(f"K-means con k={n_clusters_sel} grupos. Polígonos coloreados por categoría.")
    st.plotly_chart(fig_heatmap(df), use_container_width=True)

# ── TAB 2: PCA ───────────────────────────────────────────────────────────────
with tab2:
    col1, col2 = st.columns([2, 1])
    with col1:
        st.plotly_chart(fig_biplot(res), use_container_width=True)
        st.caption(
            "Las flechas doradas muestran la dirección e intensidad de cada variable "
            "en el espacio PCA. Las variables (inv.) ya están invertidas: mayor valor = mejor."
        )
    with col2:
        st.plotly_chart(fig_varianza(res), use_container_width=True)
        ve_acum = res["ve"][:2].sum()
        st.info(f"PC1 + PC2 explican el **{ve_acum:.1%}** de la varianza total.")

    st.markdown("#### Cargas factoriales (loadings)")
    ld = res["loadings"].round(3).style.background_gradient(cmap="RdYlGn", axis=None, vmin=-1, vmax=1)
    st.dataframe(ld, use_container_width=True)

# ── TAB 3: Clustering ────────────────────────────────────────────────────────
with tab3:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(fig_silhouette(res, n_clusters_sel), use_container_width=True)
        k_opt = max(res["sil"], key=res["sil"].get)
        st.info(f"K óptimo por silhouette: **k={k_opt}** (score={res['sil'][k_opt]:.3f}). "
                f"Usando k={n_clusters_sel} según slider.")
    with col2:
        st.plotly_chart(fig_radar(df, n_clusters_sel), use_container_width=True)

    st.markdown("#### Estadísticas por grupo")
    vars_show = ["indice", "ipm", "cobertura_agua", "analfabetismo",
                 "internet_hogares", "cobertura_educacion", "nbi"]
    resumen = (df.groupby("cluster_n")[vars_show]
                 .mean().round(2).reset_index()
                 .rename(columns={"cluster_n": "Grupo", "indice": "Índice"}))
    st.dataframe(
        resumen.style.background_gradient(
            subset=["Índice", "cobertura_agua", "cobertura_educacion", "internet_hogares"],
            cmap="RdYlGn"),
        use_container_width=True,
    )

# ── TAB 4: Autocorrelación ───────────────────────────────────────────────────
with tab4:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(fig_moran(res), use_container_width=True)
        if res["moran_p"] < 0.05:
            st.success(
                f"**Autocorrelación espacial positiva significativa** "
                f"(I = {res['moran_I']:.4f}, p = {res['moran_p']:.4f}). "
                "Los departamentos con alto bienestar tienden a rodearse de departamentos similares. "
                "Pesos calculados con criterio **Queen** sobre polígonos reales del shapefile ADM1."
            )
        else:
            st.warning("No se detecta autocorrelación espacial significativa.")
    with col2:
        st.plotly_chart(fig_lisa(df, geojson), use_container_width=True)
        st.caption(
            "**HH** = foco de alto bienestar · **LL** = foco de bajo bienestar · "
            "**HL/LH** = outliers espaciales · **NS** = no significativo (p ≥ 0.05) · "
            "Adyacencia determinada por polígonos reales (Queen)."
        )

    st.markdown("#### Clasificación LISA por departamento")
    lisa_tab = (df[["departamento", "indice", "lisa", "cluster_n"]]
                .sort_values("lisa")
                .rename(columns={"departamento": "Departamento",
                                 "indice": "Índice", "lisa": "LISA", "cluster_n": "Grupo"}))
    st.dataframe(lisa_tab, use_container_width=True, hide_index=True)

# ── TAB 5: Ranking ───────────────────────────────────────────────────────────
with tab5:
    st.plotly_chart(fig_ranking(df), use_container_width=True)

# ── TAB 6: Datos ─────────────────────────────────────────────────────────────
with tab6:
    st.markdown("#### Dataset completo — Datos reales DANE 2025 fusionados con COL_adm1.shp")
    cols_show = ["ranking", "departamento", "indice", "cluster_n", "lisa",
                 "ipm", "cobertura_agua", "analfabetismo",
                 "internet_hogares", "cobertura_educacion", "nbi"]
    # Filtrar solo columnas que existen
    cols_show = [c for c in cols_show if c in df.columns]
    col_rename = {
        "ranking": "#", "departamento": "Departamento", "indice": "Índice",
        "cluster_n": "Grupo", "lisa": "LISA", "ipm": "IPM 2025 (%)",
        "cobertura_agua": "Acueducto (%)", "analfabetismo": "Analfa. (%)",
        "internet_hogares": "Internet (%)", "cobertura_educacion": "Asistencia Esc. (%)",
        "nbi": "Sin agua mejorada (%)",
    }
    tabla = df[cols_show].sort_values("ranking").rename(columns=col_rename)
    st.dataframe(
        tabla.style.background_gradient(subset=["Índice"], cmap="RdYlGn"),
        use_container_width=True, hide_index=True,
    )
    csv = tabla.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Descargar CSV",
        data=csv,
        file_name="bienestar_territorial_colombia_2025.csv",
        mime="text/csv",
    )

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Fuentes: DANE · IPM Departamental 2025 · ECV 2025 (acueducto, internet, asistencia escolar)  |  "
    "Cartografía: GADM COL_adm1.shp (33 departamentos)  |  "
    "Pesos espaciales: Queen (adyacencia de polígonos)  |  "
    "Estadística Espacial + Machine Learning Clásico · 2026-1"
)