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
# Estilos
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main-title  { font-size:2.2rem; font-weight:700; color:#1f4e79; text-align:center; margin-bottom:.3rem; }
    .subtitle    { font-size:1rem; color:#555; text-align:center; margin-bottom:2rem; }
    .metric-card { background:linear-gradient(135deg,#1f4e79,#2e75b6); border-radius:12px;
                   padding:1rem 1.2rem; color:white; text-align:center; }
    .metric-card h3 { font-size:1.8rem; margin:0; }
    .metric-card p  { font-size:.85rem; margin:0; opacity:.85; }
    .section-title  { font-size:1.3rem; font-weight:600; color:#1f4e79;
                      border-left:4px solid #2e75b6; padding-left:.6rem; margin:1.5rem 0 .8rem; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Sidebar – carga
# ─────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/artificial-intelligence.png", width=80)
    st.markdown("## ⚙️ Panel de Control")
    st.markdown("---")
    st.markdown("**1. Carga tu dataset**")
    uploaded_file = st.file_uploader(
        "Sube el archivo CSV de Kaggle", type=["csv"],
        help="Dataset: Jobs in Data (Kaggle)"
    )
    st.markdown("""<small>📥 <a href='https://www.kaggle.com/datasets/hummaamqaasim/jobs-in-data'
    target='_blank'>kaggle.com → Jobs in Data</a></small>""", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**2. Filtros**")

# ─────────────────────────────────────────────
# Dataset de demo con TODAS las columnas reales
# ─────────────────────────────────────────────
@st.cache_data
def load_demo_data():
    np.random.seed(42)
    n = 600
    job_titles = ["Data Scientist","ML Engineer","Data Engineer","AI Researcher",
                  "Data Analyst","MLOps Engineer","NLP Engineer","Computer Vision Engineer","BI Analyst"]
    job_category_map = {
        "Data Scientist":"Data Science","ML Engineer":"Machine Learning","Data Engineer":"Data Engineering",
        "AI Researcher":"AI Research","Data Analyst":"Data Analysis","MLOps Engineer":"MLOps",
        "NLP Engineer":"NLP","Computer Vision Engineer":"Computer Vision","BI Analyst":"Business Intelligence"
    }
    experience   = ["EN","MI","SE","EX"]
    company_size = ["S","M","L"]
    work_setting = ["Remote","In-person","Hybrid"]
    emp_type     = ["FT","PT","CT","FL"]
    currencies   = ["USD","EUR","GBP","CAD"]
    countries    = ["US","GB","CA","DE","IN","FR","ES","AU","BR","MX"]
    years        = [2020,2021,2022,2023,2024]
    salary_base  = {"Data Scientist":110000,"ML Engineer":130000,"Data Engineer":120000,
                    "AI Researcher":140000,"Data Analyst":85000,"MLOps Engineer":135000,
                    "NLP Engineer":125000,"Computer Vision Engineer":128000,"BI Analyst":80000}
    exp_mult     = {"EN":.65,"MI":.90,"SE":1.10,"EX":1.40}
    rows = []
    for _ in range(n):
        jt  = np.random.choice(job_titles)
        exp = np.random.choice(experience, p=[.20,.30,.35,.15])
        loc = np.random.choice(countries)
        cur = "USD" if loc=="US" else np.random.choice(currencies)
        base= salary_base[jt]*exp_mult[exp]
        sal = int(base*np.random.uniform(.75,1.25))
        rows.append({
            "work_year":         np.random.choice(years),
            "job_title":         jt,
            "job_category":      job_category_map[jt],
            "salary_currency":   cur,
            "salary":            int(sal * (.85 if cur!="USD" else 1)),
            "salary_in_usd":     sal,
            "employee_residence":loc,
            "experience_level":  exp,
            "employment_type":   np.random.choice(emp_type, p=[.80,.05,.10,.05]),
            "work_setting":      np.random.choice(work_setting, p=[.40,.35,.25]),
            "company_location":  loc,
            "company_size":      np.random.choice(company_size, p=[.15,.50,.35]),
        })
    return pd.DataFrame(rows)

# ─────────────────────────────────────────────
# Carga con detección de delimitador
# ─────────────────────────────────────────────
if uploaded_file:
    raw = uploaded_file.read()
    text = None
    for enc in ["utf-8","utf-8-sig","latin-1"]:
        try:
            text = raw.decode(enc); break
        except Exception:
            pass
    if text is None:
        text = raw.decode("latin-1")
    first_line = text.split("\n")[0]
    delimiters = {",": first_line.count(","), ";": first_line.count(";"), "\t": first_line.count("\t")}
    sep = max(delimiters, key=delimiters.get)
    try:
        df = pd.read_csv(StringIO(text), sep=sep)
        source = f"📂 Dataset cargado ({len(df):,} registros, separador: '{sep}')"
    except Exception as e:
        st.error(f"No se pudo leer el archivo: {e}")
        st.stop()
else:
    df = load_demo_data()
    source = "🔬 Dataset de demostración (600 registros simulados)"

# Validar columnas mínimas
required_cols = {"job_title","experience_level","salary_in_usd","company_size","work_setting"}
if not required_cols.issubset(df.columns):
    st.error(f"Columnas encontradas: {list(df.columns)}\nRequeridas: {list(required_cols)}")
    st.stop()

# ─────────────────────────────────────────────
# Filtros sidebar
# ─────────────────────────────────────────────
EXP_MAP  = {"EN":"Entry (Junior)","MI":"Mid","SE":"Senior","EX":"Executive"}
SIZE_MAP = {"S":"Pequeña","M":"Mediana","L":"Grande"}

with st.sidebar:
    exp_opts = sorted(df["experience_level"].unique())
    exp_sel  = st.multiselect("Nivel de experiencia", exp_opts, default=exp_opts,
                              format_func=lambda x: EXP_MAP.get(x,x))

    size_opts = sorted(df["company_size"].unique())
    size_sel  = st.multiselect("Tamaño de empresa", size_opts, default=size_opts,
                               format_func=lambda x: SIZE_MAP.get(x,x))

    ws_opts = sorted(df["work_setting"].unique())
    ws_sel  = st.multiselect("Modalidad de trabajo", ws_opts, default=ws_opts)

    if "job_category" in df.columns:
        cat_opts = sorted(df["job_category"].unique())
        cat_sel  = st.multiselect("Categoría profesional", cat_opts, default=cat_opts)
    else:
        cat_sel = None

    sal_min = int(df["salary_in_usd"].min())
    sal_max = int(df["salary_in_usd"].max())
    sal_range = st.slider("Rango salarial (USD)", sal_min, sal_max, (sal_min, sal_max), step=5000)

# Aplicar filtros
mask = (
    df["experience_level"].isin(exp_sel) &
    df["company_size"].isin(size_sel) &
    df["work_setting"].isin(ws_sel) &
    df["salary_in_usd"].between(sal_range[0], sal_range[1])
)
if cat_sel is not None and "job_category" in df.columns:
    mask &= df["job_category"].isin(cat_sel)
df_f = df[mask].copy()

# Labels amigables
df_f["exp_label"]  = df_f["experience_level"].map(EXP_MAP).fillna(df_f["experience_level"])
df_f["size_label"] = df_f["company_size"].map(SIZE_MAP).fillna(df_f["company_size"])

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown('<div class="main-title">🤖 Análisis Salarial en IA, ML y Ciencia de Datos</div>', unsafe_allow_html=True)
st.markdown(f'<div class="subtitle">{source} &nbsp;|&nbsp; <b>{len(df_f):,}</b> registros filtrados</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📋 Exploración", "📊 Distribuciones", "🔥 Comparativas",
    "🌐 Geografía", "📈 Tendencias", "🧩 Analítica Avanzada"
])

# ══════════════════════════════════════════════
# TAB 1 – EXPLORACIÓN
# ══════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">Indicadores Clave</div>', unsafe_allow_html=True)
    c1,c2,c3,c4,c5 = st.columns(5)
    metrics = [
        (f"{len(df_f):,}", "Registros"),
        (f"${df_f['salary_in_usd'].mean():,.0f}", "Salario Promedio"),
        (f"${df_f['salary_in_usd'].median():,.0f}", "Salario Mediano"),
        (f"${df_f['salary_in_usd'].max():,.0f}", "Salario Máximo"),
        (df_f["job_title"].value_counts().index[0] if len(df_f) else "—", "Rol más frecuente"),
    ]
    for col, (val, label) in zip([c1,c2,c3,c4,c5], metrics):
        col.markdown(f'<div class="metric-card"><h3 style="font-size:1.3rem">{val}</h3><p>{label}</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Vista Previa del Dataset</div>', unsafe_allow_html=True)
    st.dataframe(df_f.head(50), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-title">Estadísticas Descriptivas</div>', unsafe_allow_html=True)
        st.dataframe(df_f[["salary","salary_in_usd","work_year"]].describe().round(2), use_container_width=True)
    with col_b:
        st.markdown('<div class="section-title">Valores Nulos por Columna</div>', unsafe_allow_html=True)
        null_df = pd.DataFrame({
            "Columna": df_f.columns,
            "Nulos": df_f.isnull().sum().values,
            "% Nulos": (df_f.isnull().sum().values / max(len(df_f),1) * 100).round(2)
        })
        st.dataframe(null_df, use_container_width=True)

    st.markdown('<div class="section-title">Distribución por Tipo de Empleo</div>', unsafe_allow_html=True)
    emp_map = {"FT":"Tiempo completo","PT":"Tiempo parcial","CT":"Contrato","FL":"Freelance"}
    if "employment_type" in df_f.columns:
        emp_counts = df_f["employment_type"].map(emp_map).fillna(df_f["employment_type"]).value_counts().reset_index()
        emp_counts.columns = ["Tipo","Cantidad"]
        fig_emp = px.pie(emp_counts, names="Tipo", values="Cantidad",
                         color_discrete_sequence=px.colors.sequential.Blues_r,
                         hole=0.4)
        st.plotly_chart(fig_emp, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 2 – DISTRIBUCIONES
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">Histograma de Salarios (USD)</div>', unsafe_allow_html=True)
    fig_hist = px.histogram(df_f, x="salary_in_usd", nbins=50,
                            color_discrete_sequence=["#2e75b6"],
                            labels={"salary_in_usd":"Salario Anual (USD)"})
    fig_hist.update_layout(bargap=0.04)
    st.plotly_chart(fig_hist, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown('<div class="section-title">Por Nivel de Experiencia</div>', unsafe_allow_html=True)
        fig_box1 = px.box(df_f, x="exp_label", y="salary_in_usd",
                          color="exp_label",
                          category_orders={"exp_label":["Entry (Junior)","Mid","Senior","Executive"]},
                          labels={"salary_in_usd":"Salario (USD)","exp_label":"Experiencia"},
                          color_discrete_sequence=px.colors.qualitative.Bold)
        st.plotly_chart(fig_box1, use_container_width=True)
    with col2:
        st.markdown('<div class="section-title">Por Tamaño de Empresa</div>', unsafe_allow_html=True)
        fig_vio = px.violin(df_f, x="size_label", y="salary_in_usd",
                            color="size_label", box=True,
                            labels={"salary_in_usd":"Salario (USD)","size_label":"Tamaño"},
                            color_discrete_sequence=["#1f4e79","#2e75b6","#70b0e0"])
        st.plotly_chart(fig_vio, use_container_width=True)

    st.markdown('<div class="section-title">Por Modalidad de Trabajo</div>', unsafe_allow_html=True)
    fig_ws = px.box(df_f, x="work_setting", y="salary_in_usd",
                    color="work_setting",
                    labels={"salary_in_usd":"Salario (USD)","work_setting":"Modalidad"},
                    color_discrete_sequence=px.colors.qualitative.Pastel)
    st.plotly_chart(fig_ws, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 3 – COMPARATIVAS
# ══════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">Top 15 Roles por Salario Mediano</div>', unsafe_allow_html=True)
    top15 = (df_f.groupby("job_title")["salary_in_usd"]
               .median().sort_values(ascending=True).tail(15).reset_index())
    top15.columns = ["Rol","Salario Mediano"]
    fig_bar = px.bar(top15, x="Salario Mediano", y="Rol", orientation="h",
                     color="Salario Mediano", color_continuous_scale="Blues",
                     labels={"Salario Mediano":"Salario Mediano (USD)"})
    st.plotly_chart(fig_bar, use_container_width=True)

    if "job_category" in df_f.columns:
        st.markdown('<div class="section-title">Salario por Categoría Profesional</div>', unsafe_allow_html=True)
        cat_sal = (df_f.groupby("job_category")["salary_in_usd"]
                     .median().sort_values(ascending=False).reset_index())
        cat_sal.columns = ["Categoría","Salario Mediano"]
        fig_cat = px.bar(cat_sal, x="Categoría", y="Salario Mediano",
                         color="Salario Mediano", color_continuous_scale="Blues",
                         labels={"Salario Mediano":"Salario Mediano (USD)"})
        fig_cat.update_xaxes(tickangle=-30)
        st.plotly_chart(fig_cat, use_container_width=True)

    st.markdown('<div class="section-title">Mapa de Calor: Categoría × Experiencia</div>', unsafe_allow_html=True)
    pivot_col = "job_category" if "job_category" in df_f.columns else "job_title"
    pivot = df_f.pivot_table(values="salary_in_usd", index=pivot_col,
                             columns="exp_label", aggfunc="median")
    pivot = pivot.reindex(columns=["Entry (Junior)","Mid","Senior","Executive"], fill_value=np.nan)
    fig_heat = px.imshow(pivot, text_auto=".0f", aspect="auto",
                         color_continuous_scale="Blues",
                         labels={"color":"Mediana USD","x":"Experiencia","y":pivot_col})
    st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown('<div class="section-title">Experiencia × Modalidad × Salario</div>', unsafe_allow_html=True)
    fig_strip = px.strip(df_f, x="exp_label", y="salary_in_usd", color="work_setting",
                         category_orders={"exp_label":["Entry (Junior)","Mid","Senior","Executive"]},
                         labels={"salary_in_usd":"Salario (USD)","exp_label":"Experiencia","work_setting":"Modalidad"})
    st.plotly_chart(fig_strip, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 4 – GEOGRAFÍA
# ══════════════════════════════════════════════
with tab4:
    col_loc = "company_location" if "company_location" in df_f.columns else None
    col_res = "employee_residence" if "employee_residence" in df_f.columns else None

    if col_loc:
        st.markdown('<div class="section-title">Top 20 Países – Volumen de Empleos</div>', unsafe_allow_html=True)
        cc = df_f[col_loc].value_counts().head(20).reset_index()
        cc.columns = ["País","Cantidad"]
        fig_geo1 = px.bar(cc, x="País", y="Cantidad",
                          color="Cantidad", color_continuous_scale="Blues")
        st.plotly_chart(fig_geo1, use_container_width=True)

        st.markdown('<div class="section-title">Top 20 Países – Salario Mediano</div>', unsafe_allow_html=True)
        sc = (df_f.groupby(col_loc)["salary_in_usd"]
                .median().sort_values(ascending=False).head(20).reset_index())
        sc.columns = ["País","Salario Mediano"]
        fig_geo2 = px.bar(sc, x="País", y="Salario Mediano",
                          color="Salario Mediano", color_continuous_scale="Blues")
        st.plotly_chart(fig_geo2, use_container_width=True)

    if col_res:
        st.markdown('<div class="section-title">Residencia del Empleado vs País de Empresa</div>', unsafe_allow_html=True)
        if col_loc:
            match = (df_f[col_res] == df_f[col_loc]).sum()
            no_match = len(df_f) - match
            fig_match = px.pie(
                values=[match, no_match],
                names=["Mismo país","País diferente"],
                color_discrete_sequence=["#1f4e79","#70b0e0"],
                hole=0.4,
                title="¿El empleado vive en el mismo país que la empresa?"
            )
            st.plotly_chart(fig_match, use_container_width=True)

    if col_loc:
        st.markdown('<div class="section-title">Mapa Coroplético – Salario Mediano por País</div>', unsafe_allow_html=True)
        map_df = (df_f.groupby(col_loc)["salary_in_usd"]
                    .median().reset_index())
        map_df.columns = ["iso_alpha","salary"]
        fig_map = px.choropleth(map_df, locations="iso_alpha",
                                color="salary", color_continuous_scale="Blues",
                                labels={"salary":"Salario Mediano (USD)","iso_alpha":"País"})
        st.plotly_chart(fig_map, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 5 – TENDENCIAS TEMPORALES
# ══════════════════════════════════════════════
with tab5:
    if "work_year" in df_f.columns:
        st.markdown('<div class="section-title">Evolución Salarial Anual</div>', unsafe_allow_html=True)
        yearly = (df_f.groupby("work_year")["salary_in_usd"]
                    .agg(["mean","median","count"]).reset_index())
        yearly.columns = ["Año","Promedio","Mediana","Registros"]
        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(x=yearly["Año"], y=yearly["Promedio"],
            mode="lines+markers", name="Promedio", line=dict(color="#1f4e79",width=2)))
        fig_trend.add_trace(go.Scatter(x=yearly["Año"], y=yearly["Mediana"],
            mode="lines+markers", name="Mediana", line=dict(color="#2e75b6",width=2,dash="dash")))
        fig_trend.update_layout(xaxis_title="Año", yaxis_title="Salario (USD)", hovermode="x unified")
        st.plotly_chart(fig_trend, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<div class="section-title">Volumen de Empleos por Año</div>', unsafe_allow_html=True)
            fig_vol = px.bar(yearly, x="Año", y="Registros",
                             color="Registros", color_continuous_scale="Blues")
            st.plotly_chart(fig_vol, use_container_width=True)
        with col_b:
            st.markdown('<div class="section-title">Modalidad de Trabajo por Año</div>', unsafe_allow_html=True)
            ws_year = (df_f.groupby(["work_year","work_setting"])
                         .size().reset_index(name="count"))
            fig_ws_yr = px.bar(ws_year, x="work_year", y="count",
                               color="work_setting", barmode="stack",
                               labels={"work_year":"Año","count":"Registros","work_setting":"Modalidad"})
            st.plotly_chart(fig_ws_yr, use_container_width=True)

        st.markdown('<div class="section-title">Top 5 Roles – Evolución Anual</div>', unsafe_allow_html=True)
        top5_roles = df_f["job_title"].value_counts().head(5).index.tolist()
        role_yr = (df_f[df_f["job_title"].isin(top5_roles)]
                     .groupby(["work_year","job_title"]).size().reset_index(name="count"))
        fig_roles = px.line(role_yr, x="work_year", y="count", color="job_title",
                            markers=True,
                            labels={"work_year":"Año","count":"Registros","job_title":"Rol"})
        st.plotly_chart(fig_roles, use_container_width=True)

        if "job_category" in df_f.columns:
            st.markdown('<div class="section-title">Salario Mediano por Categoría – Evolución</div>', unsafe_allow_html=True)
            cat_yr = (df_f.groupby(["work_year","job_category"])["salary_in_usd"]
                        .median().reset_index())
            cat_yr.columns = ["Año","Categoría","Salario Mediano"]
            fig_cat_yr = px.line(cat_yr, x="Año", y="Salario Mediano", color="Categoría",
                                 markers=True, labels={"Salario Mediano":"Salario Mediano (USD)"})
            st.plotly_chart(fig_cat_yr, use_container_width=True)

# ══════════════════════════════════════════════
# TAB 6 – ANALÍTICA AVANZADA
# ══════════════════════════════════════════════
with tab6:
    st.markdown('<div class="section-title">Ranking de Salarios por Experiencia y Modalidad</div>', unsafe_allow_html=True)
    pivot2 = df_f.pivot_table(values="salary_in_usd",
                               index="work_setting",
                               columns="exp_label",
                               aggfunc="median")
    pivot2 = pivot2.reindex(columns=["Entry (Junior)","Mid","Senior","Executive"], fill_value=np.nan)
    fig_h2 = px.imshow(pivot2, text_auto=".0f", aspect="auto",
                       color_continuous_scale="Blues",
                       labels={"color":"Mediana (USD)","x":"Experiencia","y":"Modalidad"})
    st.plotly_chart(fig_h2, use_container_width=True)

    st.markdown('<div class="section-title">Dispersión Salarial: Año vs Salario por Categoría</div>', unsafe_allow_html=True)
    if "job_category" in df_f.columns and "work_year" in df_f.columns:
        fig_scatter = px.scatter(
            df_f, x="work_year", y="salary_in_usd",
            color="job_category", size="salary_in_usd",
            hover_data=["job_title","experience_level","work_setting","company_location"],
            labels={"work_year":"Año","salary_in_usd":"Salario (USD)","job_category":"Categoría"},
            opacity=0.6
        )
        fig_scatter.update_layout(xaxis=dict(tickmode="linear"))
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown('<div class="section-title">Comparativa de Monedas vs Salario en USD</div>', unsafe_allow_html=True)
    if "salary_currency" in df_f.columns and "salary" in df_f.columns:
        cur_df = (df_f.groupby("salary_currency")
                    .agg(salary_local=("salary","median"), salary_usd=("salary_in_usd","median"),
                         count=("salary_in_usd","count"))
                    .reset_index().sort_values("salary_usd", ascending=False).head(10))
        fig_cur = go.Figure()
        fig_cur.add_trace(go.Bar(x=cur_df["salary_currency"], y=cur_df["salary_local"],
                                  name="Salario Local", marker_color="#70b0e0"))
        fig_cur.add_trace(go.Bar(x=cur_df["salary_currency"], y=cur_df["salary_usd"],
                                  name="Salario USD", marker_color="#1f4e79"))
        fig_cur.update_layout(barmode="group", xaxis_title="Moneda", yaxis_title="Salario Mediano",
                               hovermode="x unified")
        st.plotly_chart(fig_cur, use_container_width=True)

    st.markdown('<div class="section-title">Distribución de Brecha Salarial por Tamaño de Empresa</div>', unsafe_allow_html=True)
    size_exp = df_f.groupby(["size_label","exp_label"])["salary_in_usd"].median().reset_index()
    size_exp.columns = ["Tamaño","Experiencia","Salario Mediano"]
    fig_size_exp = px.bar(size_exp, x="Experiencia", y="Salario Mediano",
                          color="Tamaño", barmode="group",
                          category_orders={"Experiencia":["Entry (Junior)","Mid","Senior","Executive"]},
                          color_discrete_sequence=["#1f4e79","#2e75b6","#70b0e0"],
                          labels={"Salario Mediano":"Salario Mediano (USD)"})
    st.plotly_chart(fig_size_exp, use_container_width=True)

    st.markdown('<div class="section-title">Top 10 Países con Mayor Brecha Salarial (Max − Min por Rol)</div>', unsafe_allow_html=True)
    if "company_location" in df_f.columns:
        brecha = (df_f.groupby("company_location")["salary_in_usd"]
                    .agg(lambda x: x.max()-x.min())
                    .sort_values(ascending=False).head(10).reset_index())
        brecha.columns = ["País","Brecha Salarial (USD)"]
        fig_brecha = px.bar(brecha, x="País", y="Brecha Salarial (USD)",
                            color="Brecha Salarial (USD)", color_continuous_scale="Reds")
        st.plotly_chart(fig_brecha, use_container_width=True)

# Footer
st.markdown("---")
st.markdown(
    "<center><small>Proyecto Final S3 · Maestría en Ciencia de Datos · "
    "Dataset: Jobs in Data – Kaggle · Streamlit & Plotly</small></center>",
    unsafe_allow_html=True
)
