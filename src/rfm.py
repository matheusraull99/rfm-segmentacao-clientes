"""Calcula RFM, classifica personas e gera dashboard Plotly."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "transacoes.csv", parse_dates=["data"])
OUT = ROOT / "out"; OUT.mkdir(exist_ok=True)

HOJE = df["data"].max() + pd.Timedelta(days=1)

rfm = df.groupby("cliente_id").agg(
    recency=("data", lambda s: (HOJE - s.max()).days),
    frequency=("data", "count"),
    monetary=("valor", "sum"),
    persona_real=("persona_real", "first"),
).reset_index()

# scores 1-5 por quintil (recency invertido: menor = melhor)
rfm["R"] = pd.qcut(rfm["recency"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
rfm["F"] = pd.qcut(rfm["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
rfm["M"] = pd.qcut(rfm["monetary"],  5, labels=[1, 2, 3, 4, 5]).astype(int)


def classifica(row) -> str:
    r, f, m = row["R"], row["F"], row["M"]
    if r >= 4 and f >= 4 and m >= 4: return "Champions"
    if r >= 2 and f >= 3 and m >= 3: return "Loyal"
    if r >= 4 and f == 1:            return "New Customers"
    if r >= 3 and f <= 3:            return "Potential Loyalist"
    if r <= 2 and f >= 4 and m >= 4: return "Cant Lose"
    if r <= 2 and f >= 2:            return "At Risk"
    if r <= 2 and f <= 2 and m <= 2: return "Lost"
    return "Need Attention"


rfm["persona"] = rfm.apply(classifica, axis=1)

# KMeans complementar
scaler = StandardScaler()
X = scaler.fit_transform(rfm[["recency", "frequency", "monetary"]])
rfm["cluster"] = KMeans(n_clusters=8, n_init=10, random_state=42).fit_predict(X)

rfm.to_csv(OUT / "rfm_clientes.csv", index=False)

resumo = rfm.groupby("persona").agg(
    n_clientes=("cliente_id", "count"),
    recency_med=("recency", "median"),
    frequency_med=("frequency", "median"),
    monetary_med=("monetary", "median"),
).round(2).sort_values("monetary_med", ascending=False)
resumo.to_csv(OUT / "persona_summary.csv")
print(resumo)

# Dashboard
fig = make_subplots(rows=1, cols=3, subplot_titles=("Distribuição por persona", "Scatter R × F (cor=M)", "Receita total por persona"))
counts = rfm["persona"].value_counts()
fig.add_trace(go.Bar(x=counts.index, y=counts.values, marker_color="steelblue"), row=1, col=1)
fig.add_trace(go.Scatter(x=rfm["R"], y=rfm["F"], mode="markers",
              marker=dict(color=rfm["M"], colorscale="Viridis", showscale=True, size=6, opacity=0.6)), row=1, col=2)
receita = rfm.groupby("persona")["monetary"].sum().sort_values(ascending=False)
fig.add_trace(go.Bar(x=receita.index, y=receita.values, marker_color="darkorange"), row=1, col=3)
fig.update_layout(title="RFM Dashboard", showlegend=False, height=500, width=1400)
fig.write_html(OUT / "dashboard.html")
print(f"\nDashboard salvo em {OUT/'dashboard.html'}")
