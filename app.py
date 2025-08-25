
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="Queimadas — Brasil (Focado)", page_icon="🔥", layout="wide")

@st.cache_data
def load_default():
    return pd.read_csv("data/queimadas_brasil_sintetico_focado.csv", parse_dates=["date"])

# Sidebar: only data and filters
with st.sidebar:
    st.header("📁 Dados")
    up = st.file_uploader("Envie CSV (opcional)", type=["csv"])
    if up is not None:
        try:
            df = pd.read_csv(up, parse_dates=["date"])
        except Exception:
            df = pd.read_csv(up)
        fonte = "CSV enviado"
    else:
        df = load_default()
        fonte = "Dataset padrão (sintético, focado no Brasil)"
    st.caption(f"Fonte: **{fonte}**")

    st.divider()
    st.header("🔎 Filtros")
    if "date" in df:
        dmin, dmax = pd.to_datetime(df["date"]).min(), pd.to_datetime(df["date"]).max()
        d1, d2 = st.date_input("Período", value=(dmin, dmax))
    else:
        d1 = d2 = None
    biome = st.multiselect("Bioma", sorted(df["biome"].dropna().unique()) if "biome" in df else [])
    uf = st.multiselect("UF", sorted(df["state"].dropna().unique()) if "state" in df else [])

dff = df.copy()
if d1 and d2 and "date" in dff:
    dff = dff[(pd.to_datetime(dff["date"]).dt.date >= d1) & (pd.to_datetime(dff["date"]).dt.date <= d2)]
if biome and "biome" in dff: dff = dff[dff["biome"].isin(biome)]
if uf and "state" in dff: dff = dff[dff["state"].isin(uf)]

tabs = st.tabs(["🏠 Home", "🗺️ Mapa", "📊 KPIs", "📈 Série Temporal", "🔬 Teste simples"])

# Home tab
with tabs[0]:
    st.title("Dashboard de Queimadas — Brasil")
    st.subheader("Análise de Queimadas — Projeto Acadêmico")
    st.markdown("""
    Este painel apresenta uma análise de queimadas/focos de calor no Brasil, com dados **sintéticos** (para demonstração).
    Ele inclui:
    - Mapa dos eventos com intensidade (FRP)
    - KPIs e distribuições
    - Série temporal diária
    - Um teste de hipótese simples com **IC95%**
    """)
    st.markdown("#### Tipos de variáveis")
    dtypes_df = pd.DataFrame({
        "coluna": dff.columns,
        "dtype": [str(t) for t in dff.dtypes],
        "tipo": ["Inteiro" if pd.api.types.is_integer_dtype(t)
                 else "Decimal" if pd.api.types.is_float_dtype(t)
                 else "Data/Tempo" if pd.api.types.is_datetime64_any_dtype(t)
                 else "Categórico/Textual" for t in dff.dtypes]
    })
    st.dataframe(dtypes_df, use_container_width=True)
    st.markdown("#### Amostra dos dados")
    st.dataframe(dff.head(20), use_container_width=True)

# Map tab
with tabs[1]:
    st.header("🗺️ Mapa (FRP como cor) — Brasil focado")
    if {"lat","lon"}.issubset(dff.columns):
        fig = px.scatter_mapbox(
            dff, lat="lat", lon="lon", color="frp_mw",
            color_continuous_scale="OrRd",
            hover_name="state",
            hover_data={"biome":True, "hotspots":True, "pm25":True, "lat":False, "lon":False},
            zoom=3.4, center={"lat": -14.0, "lon": -55.0},
            height=520
        )
        fig.update_layout(mapbox_style="carto-positron", margin=dict(l=0,r=0,t=40,b=0))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Adicione colunas 'lat' e 'lon' para ver o mapa.")

# KPIs tab
with tabs[2]:
    st.header("📊 KPIs")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Focos (soma)", f"{int(dff.get('hotspots', pd.Series([0])).sum()):,}")
    col2.metric("FRP médio (MW)", f"{float(dff.get('frp_mw', pd.Series([np.nan])).mean()):,.1f}")
    col3.metric("PM2.5 médio", f"{float(dff.get('pm25', pd.Series([np.nan])).mean()):.1f}")
    col4.metric("Alertas", f"{int(dff.get('alert_sent', pd.Series([0])).sum()):,}")

    num_cols = [c for c in dff.select_dtypes(include=[np.number]).columns if dff[c].nunique()>1]
    if num_cols:
        sel = st.selectbox("Distribuição", num_cols, index=num_cols.index("frp_mw") if "frp_mw" in num_cols else 0)
        st.plotly_chart(px.histogram(dff, x=sel, nbins=30, title=f"Distribuição de {sel}"), use_container_width=True)

# Time Series tab
with tabs[3]:
    st.header("📈 Série Temporal")
    if "date" in dff:
        daily = dff.groupby(pd.to_datetime(dff["date"]).dt.date).agg({"hotspots":"sum","frp_mw":"mean"}).reset_index()
        daily.rename(columns={"date":"dia"}, inplace=True)
        st.plotly_chart(px.line(daily, x="dia", y=["hotspots","frp_mw"], markers=True, title="Focos (soma) e FRP médio por dia"),
                        use_container_width=True)
    else:
        st.info("Inclua coluna 'date' para a série temporal.")

# Hypothesis Test tab
with tabs[4]:
    st.header("🔬 Teste de hipótese (Welch) — FRP: próximo vs distante de urbano")
    if {"frp_mw","near_urban"}.issubset(dff.columns):
        A = dff.loc[dff["near_urban"]==1, "frp_mw"].dropna().values
        B = dff.loc[dff["near_urban"]==0, "frp_mw"].dropna().values
        if len(A)>1 and len(B)>1:
            mx, my = A.mean(), B.mean()
            vx, vy = A.var(ddof=1), B.var(ddof=1)
            se = np.sqrt(vx/len(A) + vy/len(B))
            t = (mx - my)/se if se>0 else np.nan
            from math import erf, sqrt
            p = 2*(1 - 0.5*(1+erf(abs(t)/np.sqrt(2)))) if se>0 else np.nan
            diff = mx - my
            lo, hi = diff - 1.96*se, diff + 1.96*se
            st.write(f"**t = {t:.3f} | p ≈ {p:.4f} | Diferença = {diff:,.2f} | IC95%: [{lo:,.2f}, {hi:,.2f}]**")
        else:
            st.caption("Amostra insuficiente para o teste.")
    else:
        st.caption("Inclua colunas 'frp_mw' e 'near_urban'.")
