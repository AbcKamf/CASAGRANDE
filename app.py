import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from io import StringIO

# ─────────────────────────────────────────────
# Configuración de la página
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Análisis Salarial – IA, ML y Ciencia de Datos",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Estilos personalizados
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f4e79;
        text-align: center;
        margin-bottom: 0.3rem;
    }
    .subtitle {
        font-size: 1rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1f4e79, #2e75b6);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        color: white;
        text-align: center;
    }
    .metric-card h3 { font-size: 1.8rem; margin: 0; }
    .metric-card p  { font-size: 0.85rem; margin: 0; opacity: 0.85; }
    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #1f4e79;
        border-left: 4px solid #2e75b6;
        padding-left: 0.6rem;
        margin: 1.5rem 0 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Sidebar – carga de datos
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
    st.markdown("## ⚙️ Panel de Control")
    st.markdown("---")
    st.markdown("**1. Carga tu dataset**")
    uploaded_file = st.file_uploader(
        "Sube el archivo CSV de Kaggle",
        type=["csv"],
        help="Dataset: Data Science Salaries (Kaggle)"
    )
    st.markdown("""
    <small>📥 Descarga el dataset en:<br>
    <a href='https://www.kaggle.com/datasets/hummaamqaasim/jobs-in-data' target='_blank'>
    kaggle.com → Jobs in Data</a></small>
    """, unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**2. Filtros**")

# ─────────────────────────────────────────────
# Carga o dataset de demo
# ─────────────────────────────────────────────
@st.cache_data
def load_demo_data():
    np.random.seed(42)
    n = 500
    job_titles = [
        "Data Scientist", "ML Engineer", "Data Engineer",
        "AI Researcher", "Data Analyst", "MLOps Engineer",
        "NLP Engineer", "Computer Vision Engineer", "BI Analyst"
    ]
    experience = ["EN", "MI", "SE", "EX"]
    company_size = ["S", "M", "L"]
    remote_ratio = [0, 50, 100]
    countries = ["US", "GB", "CA", "DE", "IN", "FR", "ES", "AU", "BR", "MX"]
    years = [2020, 2021, 2022, 2023, 2024]

    salary_base = {
        "Data Scientist": 110000, "ML Engineer": 130000, "Data Engineer": 120000,
        "AI Researcher": 140000, "Data Analyst": 85000, "MLOps Engineer": 135000,
        "NLP Engineer": 125000, "Computer Vision Engineer": 128000, "BI Analyst": 80000
    }
    exp_mult = {"EN": 0.65, "MI": 0.90, "SE": 1.10, "EX": 1.40}

    rows = []
    for _ in range(n):
        jt = np.random.choice(job_titles)
        exp = np.random.choice(experience, p=[0.2, 0.3, 0.35, 0.15])
        base = salary_base[jt] * exp_mult[exp]
        salary = int(base * np.random.uniform(0.75, 1.25))
        rows.append({
            "work_year": np.random.choice(years),
            "job_title": jt,
            "experience_level": exp,
            "company_size": np.random.choice(company_size, p=[0.15, 0.50, 0.35]),
            "remote_ratio": np.random.choice(remote_ratio, p=[0.30, 0.15, 0.55]),
            "company_location": np.random.choice(countries),
            "salary_in_usd": salary,
        })
    return pd.DataFrame(rows)

if uploaded_file:
    # Auto-detectar delimitador: prueba coma, punto y coma y tabulación
    raw = uploaded_file.read()
    for enc in ["utf-8", "latin-1", "utf-8-sig"]:
        try:
            text = raw.decode(enc)
            break
        except Exception:
            text = raw.decode("latin-1")
    # Detectar delimitador contando ocurrencias en la primera línea
    first_line = text.split("\n")[0]
    delimiters = {",": first_line.count(","), ";": first_line.count(";"), "\t": first_line.count("\t")}
    sep = max(delimiters, key=delimiters.get)
    try:
        df = pd.read_csv(StringIO(text), sep=sep)
        source = f"📂 Dataset cargado por el usuario (delimitador detectado: '{sep}')"
    except Exception as e:
        st.error(f"No se pudo leer el archivo: {e}")
        st.stop()
else:
    df = load_demo_data()
    source = "🔬 Dataset de demostración (500 registros simulados)"

# Normalizar columnas mínimas
required_cols = {"job_title", "experience_level", "salary_in_usd", "company_size", "remote_ratio"}
if not required_cols.issubset(df.columns):
    st.error(
        f"⚠️ El CSV no contiene las columnas esperadas.\n\n"
        f"**Columnas encontradas:** {list(df.columns)}\n\n"
        f"**Columnas requeridas:** {list(required_cols)}\n\n"
        "Asegúrate de usar el dataset **Jobs in Data** de Kaggle."
    )
    st.stop()

# ─────────────────────────────────────────────
# Filtros en sidebar (después de cargar datos)
# ─────────────────────────────────────────────
with st.sidebar:
    exp_map = {"EN": "Junior", "MI": "Mid", "SE": "Senior", "EX": "Executive"}
    exp_options = sorted(df["experience_level"].unique())
    exp_selected = st.multiselect(
        "Nivel de experiencia",
        options=exp_options,
        default=exp_options,
        format_func=lambda x: exp_map.get(x, x)
    )
    size_options = sorted(df["company_size"].unique())
    size_selected = st.multiselect(
        "Tamaño de empresa", options=size_options, default=size_options
    )
    sal_min, sal_max = int(df["salary_in_usd"].min()), int(df["salary_in_usd"].max())
    sal_range = st.slider(
        "Rango salarial (USD)", sal_min, sal_max, (sal_min, sal_max), step=5000
    )

df_f = df[
    df["experience_level"].isin(exp_selected) &
    df["company_size"].isin(size_selected) &
    df["salary_in_usd"].between(sal_range[0], sal_range[1])
]

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<div class="main-title">🤖 Análisis Salarial en IA, ML y Ciencia de Datos</div>', unsafe_allow_html=True)
st.markdown(f'<div class="subtitle">{source} &nbsp;|&nbsp; {len(df_f):,} registros filtrados</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📋 Exploración", "📊 Distribuciones", "🔥 Comparativas", "🌐 Geografía", "📈 Tendencias"
])

# ── TAB 1: Exploración inicial ────────────────
with tab1:
    st.markdown('<div class="section-title">Resumen del Dataset</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card"><h3>{len(df_f):,}</h3><p>Registros</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card"><h3>${df_f['salary_in_usd'].mean():,.0f}</h3><p>Salario Promedio</p></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="metric-card"><h3>${df_f['salary_in_usd'].median():,.0f}</h3><p>Salario Mediano</p></div>""", unsafe_allow_html=True)
    with c4:
        top_job = df_f["job_title"].value_counts().index[0] if len(df_f) > 0 else "—"
        st.markdown(f"""<div class="metric-card"><h3 style='font-size:1.1rem'>{top_job}</h3><p>Rol más frecuente</p></div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-title">Vista Previa de Datos</div>', unsafe_allow_html=True)
    st.dataframe(df_f.head(50), use_container_width=True)

    st.markdown('<div class="section-title">Estadísticas Descriptivas</div>', unsafe_allow_html=True)
    st.dataframe(df_f.describe().round(2), use_container_width=True)

    st.markdown('<div class="section-title">Valores Nulos por Columna</div>', unsafe_allow_html=True)
    null_df = pd.DataFrame({
        "Columna": df_f.columns,
        "Nulos": df_f.isnull().sum().values,
        "% Nulos": (df_f.isnull().sum().values / len(df_f) * 100).round(2)
    })
    st.dataframe(null_df, use_container_width=True)

# ── TAB 2: Distribuciones ─────────────────────
with tab2:
    st.markdown('<div class="section-title">Distribución Salarial</div>', unsafe_allow_html=True)
    fig = px.histogram(
        df_f, x="salary_in_usd", nbins=40, color_discrete_sequence=["#2e75b6"],
        labels={"salary_in_usd": "Salario (USD)"},
        title="Distribución de Salarios Anuales"
    )
    fig.update_layout(bargap=0.05)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">Por Nivel de Experiencia</div>', unsafe_allow_html=True)
        fig2 = px.box(
            df_f, x="experience_level", y="salary_in_usd",
            color="experience_level",
            labels={"salary_in_usd": "Salario (USD)", "experience_level": "Experiencia"},
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        st.plotly_chart(fig2, use_container_width=True)
    with col2:
        st.markdown('<div class="section-title">Por Tamaño de Empresa</div>', unsafe_allow_html=True)
        fig3 = px.violin(
            df_f, x="company_size", y="salary_in_usd",
            color="company_size", box=True,
            labels={"salary_in_usd": "Salario (USD)", "company_size": "Tamaño"},
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        st.plotly_chart(fig3, use_container_width=True)

# ── TAB 3: Comparativas ──────────────────────
with tab3:
    st.markdown('<div class="section-title">Top 10 Roles por Salario Mediano</div>', unsafe_allow_html=True)
    top10 = (df_f.groupby("job_title")["salary_in_usd"]
               .median().sort_values(ascending=True).tail(10).reset_index())
    fig4 = px.bar(
        top10, x="salary_in_usd", y="job_title", orientation="h",
        color="salary_in_usd", color_continuous_scale="Blues",
        labels={"salary_in_usd": "Salario Mediano (USD)", "job_title": "Rol"}
    )
    st.plotly_chart(fig4, use_container_width=True)

    st.markdown('<div class="section-title">Salario por Modalidad de Trabajo</div>', unsafe_allow_html=True)
    remote_map = {0: "Presencial", 50: "Híbrido", 100: "Remoto"}
    df_f2 = df_f.copy()
    df_f2["modalidad"] = df_f2["remote_ratio"].map(remote_map).fillna("Otro")
    fig5 = px.box(
        df_f2, x="modalidad", y="salary_in_usd",
        color="modalidad",
        labels={"salary_in_usd": "Salario (USD)", "modalidad": "Modalidad"},
        color_discrete_sequence=["#1f4e79", "#2e75b6", "#70b0e0"]
    )
    st.plotly_chart(fig5, use_container_width=True)

    st.markdown('<div class="section-title">Mapa de Calor: Rol vs Experiencia</div>', unsafe_allow_html=True)
    pivot = df_f.pivot_table(
        values="salary_in_usd", index="job_title",
        columns="experience_level", aggfunc="median"
    )
    fig6 = px.imshow(
        pivot, text_auto=".0f", aspect="auto",
        color_continuous_scale="Blues",
        labels={"color": "Mediana (USD)"}
    )
    st.plotly_chart(fig6, use_container_width=True)

# ── TAB 4: Geografía ─────────────────────────
with tab4:
    if "company_location" in df_f.columns:
        st.markdown('<div class="section-title">Distribución por País</div>', unsafe_allow_html=True)
        country_counts = df_f["company_location"].value_counts().reset_index()
        country_counts.columns = ["País", "Cantidad"]
        fig7 = px.bar(
            country_counts.head(15), x="País", y="Cantidad",
            color="Cantidad", color_continuous_scale="Blues",
            title="Top 15 Países con más Ofertas"
        )
        st.plotly_chart(fig7, use_container_width=True)

        st.markdown('<div class="section-title">Salario Mediano por País (Top 15)</div>', unsafe_allow_html=True)
        sal_country = (df_f.groupby("company_location")["salary_in_usd"]
                         .median().sort_values(ascending=False).head(15).reset_index())
        sal_country.columns = ["País", "Salario Mediano"]
        fig8 = px.bar(
            sal_country, x="País", y="Salario Mediano",
            color="Salario Mediano", color_continuous_scale="Blues"
        )
        st.plotly_chart(fig8, use_container_width=True)
    else:
        st.info("El dataset no contiene columna 'company_location'.")

# ── TAB 5: Tendencias ─────────────────────────
with tab5:
    if "work_year" in df_f.columns:
        st.markdown('<div class="section-title">Evolución Salarial por Año</div>', unsafe_allow_html=True)
        yearly = (df_f.groupby("work_year")["salary_in_usd"]
                    .agg(["mean", "median"]).reset_index())
        yearly.columns = ["Año", "Promedio", "Mediana"]
        fig9 = go.Figure()
        fig9.add_trace(go.Scatter(x=yearly["Año"], y=yearly["Promedio"],
                                  mode="lines+markers", name="Promedio",
                                  line=dict(color="#1f4e79", width=2)))
        fig9.add_trace(go.Scatter(x=yearly["Año"], y=yearly["Mediana"],
                                  mode="lines+markers", name="Mediana",
                                  line=dict(color="#2e75b6", width=2, dash="dash")))
        fig9.update_layout(xaxis_title="Año", yaxis_title="Salario (USD)",
                           hovermode="x unified")
        st.plotly_chart(fig9, use_container_width=True)

        st.markdown('<div class="section-title">Crecimiento de Roles por Año</div>', unsafe_allow_html=True)
        top_roles = df_f["job_title"].value_counts().head(5).index.tolist()
        df_roles = df_f[df_f["job_title"].isin(top_roles)]
        role_year = (df_roles.groupby(["work_year", "job_title"])
                    .size().reset_index(name="count"))
        fig10 = px.line(
            role_year, x="work_year", y="count", color="job_title",
            markers=True,
            labels={"work_year": "Año", "count": "Registros", "job_title": "Rol"}
        )
        st.plotly_chart(fig10, use_container_width=True)
    else:
        st.info("El dataset no contiene columna 'work_year'.")

# Footer
st.markdown("---")
st.markdown(
    "<center><small>Proyecto Final S3 · Maestría en Ciencia de Datos · "
    "Dataset: Jobs in Data – Kaggle · Desarrollado con Streamlit & Plotly</small></center>",
    unsafe_allow_html=True
)
