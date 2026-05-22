"""Gera transações com mix de personas pré-definidas."""

from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent.parent / "data"; OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(2025)

HOJE = pd.Timestamp("2025-05-15")
N_CLIENTES = 5000

# perfis: (lambda_freq_compras_2anos, ticket_medio, dias_atras_ultima_compra)
PERFIS = {
    "vip":      (40, 350, 5),
    "leal":     (15, 200, 25),
    "novo":     (1,  150, 7),
    "risco":    (8,  180, 120),
    "perdido":  (2,  100, 400),
}
PESO = {"vip": .10, "leal": .25, "novo": .20, "risco": .25, "perdido": .20}

rows = []
for cid in range(N_CLIENTES):
    persona = rng.choice(list(PESO), p=list(PESO.values()))
    lam, ticket, recencia_alvo = PERFIS[persona]
    n_compras = max(1, rng.poisson(lam))
    # espalhar as compras nos últimos ~730d, com última em ~recencia_alvo
    ultima = HOJE - pd.Timedelta(days=int(rng.normal(recencia_alvo, 5)))
    datas = pd.date_range(end=ultima, periods=n_compras, freq=pd.Timedelta(days=int(730 / max(n_compras, 1))))
    for d in datas:
        if d > HOJE: continue
        valor = float(rng.gamma(2.0, ticket / 2.0))
        rows.append((cid, d, valor, persona))

df = pd.DataFrame(rows, columns=["cliente_id", "data", "valor", "persona_real"])
df.to_csv(OUT / "transacoes.csv", index=False)
print(f"Gerado {len(df):,} transações | {df['cliente_id'].nunique():,} clientes únicos")
