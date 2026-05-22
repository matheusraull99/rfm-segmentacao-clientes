# Segmentação RFM de Clientes (e-commerce)

Segmentação clássica **RFM (Recency, Frequency, Monetary)** aplicada a 2 anos de transações, com:

- Score 1-5 por dimensão (quintis)
- Atribuição de **persona** (Champions, Loyal, At Risk, Lost, etc.)
- Dashboard interativo Plotly comparando personas
- Recomendação de ação por persona (input pra CRM)

## Stack

Python 3.11, pandas, numpy, scikit-learn (KMeans complementar), plotly.

## Como rodar

```bash
pip install -r requirements.txt
python src/gerar_transacoes.py    # 50k transações sintéticas
python src/rfm.py                 # calcula scores e salva relatório
```

## Personas usadas

Baseado no [grid clássico de Putler](https://www.putler.com/rfm-analysis/):

| Persona | R | F | M | Ação sugerida |
|---|---|---|---|---|
| Champions | 4-5 | 4-5 | 4-5 | Programa VIP, lançamentos antecipados |
| Loyal Customers | 2-5 | 3-5 | 3-5 | Upsell, cross-sell, embaixadores |
| Potential Loyalist | 3-5 | 1-3 | 1-3 | Onboarding com cupom |
| New Customers | 4-5 | 1 | 1 | Boas-vindas, segundo pedido |
| Promising | 3-4 | 1 | 1 | Email de retenção |
| Need Attention | 2-3 | 2-3 | 2-3 | Reativação personalizada |
| At Risk | 1-2 | 2-5 | 2-5 | Win-back urgente, desconto |
| Cant Lose Them | 1-2 | 4-5 | 4-5 | Telefonema/email do CS |
| Hibernating | 1-2 | 1-2 | 1-2 | Reativação genérica |
| Lost | 1 | 1 | 1 | Remover do CRM ativo |

## Validação cruzada (KMeans)

`src/rfm.py` também roda **KMeans com k=8** sobre (R,F,M) z-scored e mostra a matriz de confusão personas × clusters. Esperado: personas adjacentes "vazam" mas Champions × Lost ficam bem separados (sinal de que o grid faz sentido).

## Saídas

```
out/
├── rfm_clientes.csv         # 1 linha por cliente: R,F,M,scores,persona
├── persona_summary.csv      # média de R/F/M e tamanho por persona
├── dashboard.html           # 3 abas: distribuição, scatter R×F (cor=M), barras por persona
```
