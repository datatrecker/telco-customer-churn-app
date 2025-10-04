
# Previsão de Churn (Telecom) — Regressão Logística com Streamlit

Este repositório contém um artefato interativo para previsão de **churn** de clientes de uma empresa de telecomunicações usando **Regressão Logística**. A aplicação foi construída com **Streamlit** e utiliza o dataset `Telco-Customer-Churn.csv` (7.043 clientes).

## 🔧 Pipeline de Treinamento
1. **Verificação & limpeza**
   - Normalização de valores como `No internet service` / `No phone service` → `No`.
   - Conversão de `TotalCharges` para numérico (valores inválidos recebem *NaN*).
2. **Tratamento de nulos**
   - Numéricos → imputação com **mediana**.
   - Categóricos → imputação com **moda**.
3. **Codificação & escala**
   - Categóricos → **One-Hot Encoding** (ignorando categorias desconhecidas).
   - Numéricos → **padronização** (`StandardScaler`).
4. **Alvo**
   - `Churn` é o **alvo** (1 = Yes, 0 = No).
5. **Modelo**
   - **LogisticRegression** (`max_iter=1000`, `class_weight='balanced'`).

## 📊 Avaliação (hold-out 30%)

| Métrica | Valor |
|---|---|
| Accuracy | 0.744 |
| Precision | 0.511 |
| Recall | 0.797 |
| F1-score | 0.623 |
| ROC AUC | 0.844 |

Matriz de confusão: `[[1125, 427], [114, 447]]`.

> *Obs.: os valores podem variar ligeiramente devido à aleatoriedade da divisão treino/teste.*

## ▶️ Como executar localmente
```bash
# 1) Clone este repositório
# 2) Entre na pasta do projeto e instale as dependências
pip install -r requirements.txt

# 3) Rode a aplicação Streamlit
streamlit run app-churn-reglog.py
```
A aplicação sobe em `http://localhost:8501`.

## 🧪 Simulador interativo
- Interface para inserir/ajustar **todos os parâmetros** dentro das faixas do dataset.
- **Botão** para rodar a previsão.
- Exibe **probabilidade** e **classe prevista** (com controle do **limiar de decisão**).
- Mostra um quadro com as **métricas do modelo**.

## 📁 Estrutura dos arquivos
```
├── app-churn-reglog.py          # Código da aplicação Streamlit
├── requirements.txt             # Dependências
└── Telco-Customer-Churn.csv     # Dataset
```

## ✅ Notas importantes
- Se `PhoneService = No`, forçamos `MultipleLines = No`.
- Se `InternetService = No`, serviços dependentes (p.ex. `OnlineSecurity`, `StreamingTV`, etc.) são forçados para `No`.
- O app **treina o modelo a cada execução** (uso de cache para agilizar). Para produção, considere *versionar* um modelo treinado.

## 📜 Licença do dataset
O dataset é amplamente utilizado em exemplos educacionais (versão original atribuída à IBM Sample Data Sets). Inclua a atribuição apropriada se redistribuir.
