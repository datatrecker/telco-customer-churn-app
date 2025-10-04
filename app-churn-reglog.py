
# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

st.set_page_config(page_title='Previsão de Churn - Regressão Logística', layout='wide')
st.title('📉 Previsão de Churn (Telecom) — Regressão Logística')

@st.cache_data
def load_data():
    df = pd.read_csv('Telco-Customer-Churn.csv')
    df.columns = [c.strip() for c in df.columns]
    # Normalizações
    svc_cols = ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','MultipleLines']
    for col in svc_cols:
        if col in df.columns:
            df[col] = df[col].replace({'No internet service':'No', 'No phone service':'No'})
    if 'InternetService' in df.columns:
        df['InternetService'] = df['InternetService'].replace({'No internet service':'No'})
    # Coerção de TotalCharges
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    # Tenure col
    tenure_col = 'tenure' if 'tenure' in df.columns else ('Tenure' if 'Tenure' in df.columns else None)
    if tenure_col is None:
        st.error('Coluna tenure/Tenure não encontrada.'); st.stop()
    return df, tenure_col

@st.cache_data
def get_ranges(df):
    ranges = {}
    for col in df.columns:
        if col in ['Churn','customerID']:
            continue
        series = df[col]
        if col=='TotalCharges':
            series = pd.to_numeric(series, errors='coerce')
        if pd.api.types.is_numeric_dtype(series):
            ranges[col] = {'type':'numeric','min': float(np.nanmin(series)), 'max': float(np.nanmax(series))}
        else:
            series = series.replace({'No internet service':'No','No phone service':'No'})
            ranges[col] = {'type':'categorical','categories': sorted([x for x in series.dropna().unique().tolist()])}
    return ranges

@st.cache_resource
def train_model(df, tenure_col):
    target = 'Churn'
    y = df[target].map({'Yes':1,'No':0})
    X = df.drop(columns=[target, 'customerID']) if 'customerID' in df.columns else df.drop(columns=[target])

    # Garantir SeniorCitizen numérico
    if 'SeniorCitizen' in X.columns:
        X['SeniorCitizen'] = pd.to_numeric(X['SeniorCitizen'], errors='coerce')

    # Colunas
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])
    preprocess = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )
    model = LogisticRegression(max_iter=1000, class_weight='balanced', solver='liblinear', random_state=42)
    pipe = Pipeline(steps=[('preprocess', preprocess), ('model', model)])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:,1]

    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred)),
        'recall': float(recall_score(y_test, y_pred)),
        'f1': float(f1_score(y_test, y_pred)),
        'roc_auc': float(roc_auc_score(y_test, y_prob)),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'classification_report': classification_report(y_test, y_pred, target_names=['No churn','Churn'])
    }

    return pipe, metrics, X_train.columns.tolist()

# Load data and train
with st.spinner('Carregando dados e treinando modelo...'):
    df, tenure_col = load_data()
    ranges = get_ranges(df)
    model, metrics, feature_list = train_model(df, tenure_col)

st.subheader('🔎 Avaliação do modelo (hold-out 30%)')
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric('Accuracy', f"{metrics['accuracy']:.3f}")
col2.metric('Precision', f"{metrics['precision']:.3f}")
col3.metric('Recall', f"{metrics['recall']:.3f}")
col4.metric('F1-score', f"{metrics['f1']:.3f}")
col5.metric('ROC AUC', f"{metrics['roc_auc']:.3f}")

with st.expander('Ver matriz de confusão / relatório de classificação'):
    import seaborn as sns, matplotlib.pyplot as plt
    cm = np.array(metrics['confusion_matrix'])
    fig, ax = plt.subplots(1,2, figsize=(10,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax[0])
    ax[0].set_xlabel('Previsto'); ax[0].set_ylabel('Real'); ax[0].set_title('Matriz de Confusão')
    report_text = metrics['classification_report']
    ax[1].axis('off')
    ax[1].text(0, 1, 'Relatório de classificação', fontsize=12, fontweight='bold')
    ax[1].text(0, 0.95, report_text, family='monospace', fontsize=10, va='top')
    st.pyplot(fig)

st.markdown('---')
st.subheader('🧪 Simulador de um novo cliente')

# Sidebar / form de entrada
with st.form('form_pred'):
    cols = st.columns(3)
    # Helper para escolha segura de categorias
    def cat_input(label, key):
        cats = ranges[key]['categories'] if key in ranges else []
        return cols[0].selectbox(label, options=cats, index=0 if cats else None, key=key)

    def yesno(label, key):
        opt = ['No','Yes']
        default = 1 if 'Yes' in (ranges.get(key,{}).get('categories',[])) else 0
        return cols[0].selectbox(label, options=opt, index=default, key=key)

    # Campos
    gender = cat_input('Gênero', 'gender') if 'gender' in df.columns else 'Female'
    senior = cols[0].selectbox('É idoso (65+)?', options=[0,1], index=0, key='SeniorCitizen') if 'SeniorCitizen' in df.columns else 0
    partner = yesno('Partner', 'Partner') if 'Partner' in df.columns else 'No'
    dependents = yesno('Dependents', 'Dependents') if 'Dependents' in df.columns else 'No'

    ten_min = int(ranges[tenure_col]['min'])
    ten_max = int(ranges[tenure_col]['max'])
    tenure = cols[1].slider('Meses de vínculo (tenure)', min_value=ten_min, max_value=ten_max, value=min(ten_max, max(ten_min, 12)))

    phone = yesno('PhoneService', 'PhoneService') if 'PhoneService' in df.columns else 'Yes'
    mult = cat_input('MultipleLines', 'MultipleLines') if 'MultipleLines' in df.columns else 'No'

    internet = cat_input('InternetService', 'InternetService') if 'InternetService' in df.columns else 'DSL'

    def dep_service(label, key):
        if internet == 'No':
            return 'No'
        return cat_input(label, key)

    online_sec = dep_service('OnlineSecurity', 'OnlineSecurity') if 'OnlineSecurity' in df.columns else 'No'
    online_bkp = dep_service('OnlineBackup', 'OnlineBackup') if 'OnlineBackup' in df.columns else 'No'
    dev_prot = dep_service('DeviceProtection', 'DeviceProtection') if 'DeviceProtection' in df.columns else 'No'
    tech_sup = dep_service('TechSupport', 'TechSupport') if 'TechSupport' in df.columns else 'No'
    stream_tv = dep_service('StreamingTV', 'StreamingTV') if 'StreamingTV' in df.columns else 'No'
    stream_mov = dep_service('StreamingMovies', 'StreamingMovies') if 'StreamingMovies' in df.columns else 'No'

    contract = cat_input('Contract', 'Contract') if 'Contract' in df.columns else 'Month-to-month'
    paperless = yesno('PaperlessBilling', 'PaperlessBilling') if 'PaperlessBilling' in df.columns else 'Yes'
    payment = cat_input('PaymentMethod', 'PaymentMethod') if 'PaymentMethod' in df.columns else 'Electronic check'

    # Faixas numéricas
    mc_min = float(ranges['MonthlyCharges']['min']) if 'MonthlyCharges' in ranges else 0.0
    mc_max = float(ranges['MonthlyCharges']['max']) if 'MonthlyCharges' in ranges else 150.0
    monthly = cols[2].slider('MonthlyCharges', min_value=float(round(mc_min,2)), max_value=float(round(mc_max,2)), value=float(round((mc_min+mc_max)/2,2)))

    tc_min = float(ranges['TotalCharges']['min']) if 'TotalCharges' in ranges else 0.0
    tc_max = float(ranges['TotalCharges']['max']) if 'TotalCharges' in ranges else 9000.0
    total = cols[2].slider('TotalCharges', min_value=float(round(tc_min,2)), max_value=float(round(tc_max,2)), value=float(round(max(tc_min, 0.0),2)))

    # Limiar de decisão
    threshold = cols[2].slider('Limiar de decisão (prob > limiar => Churn = Yes)', min_value=0.0, max_value=1.0, step=0.01, value=0.5)

    submitted = st.form_submit_button('🔮 Rodar previsão')

if submitted:
    # Monta uma linha com os mesmos campos do dataset
    row = {}
    for col in df.columns:
        if col in ['Churn','customerID']:
            continue
        if col == tenure_col:
            row[col] = tenure
        elif col == 'gender':
            row[col] = gender
        elif col == 'SeniorCitizen':
            row[col] = senior
        elif col == 'Partner':
            row[col] = partner
        elif col == 'Dependents':
            row[col] = dependents
        elif col == 'PhoneService':
            row[col] = phone
        elif col == 'MultipleLines':
            row[col] = 'No' if phone == 'No' else mult
        elif col == 'InternetService':
            row[col] = internet
        elif col == 'OnlineSecurity':
            row[col] = 'No' if internet == 'No' else online_sec
        elif col == 'OnlineBackup':
            row[col] = 'No' if internet == 'No' else online_bkp
        elif col == 'DeviceProtection':
            row[col] = 'No' if internet == 'No' else dev_prot
        elif col == 'TechSupport':
            row[col] = 'No' if internet == 'No' else tech_sup
        elif col == 'StreamingTV':
            row[col] = 'No' if internet == 'No' else stream_tv
        elif col == 'StreamingMovies':
            row[col] = 'No' if internet == 'No' else stream_mov
        elif col == 'Contract':
            row[col] = contract
        elif col == 'PaperlessBilling':
            row[col] = paperless
        elif col == 'PaymentMethod':
            row[col] = payment
        elif col == 'MonthlyCharges':
            row[col] = monthly
        elif col == 'TotalCharges':
            row[col] = total
        else:
            # Caso apareça coluna futura não mapeada
            row[col] = df[col].iloc[0]

    X_new = pd.DataFrame([row])
    prob = float(model.predict_proba(X_new)[0,1])
    pred = 'Yes' if prob >= threshold else 'No'

    st.success(f"Probabilidade de churn: **{prob:.1%}** → Previsão: **{pred}** (limiar={threshold:.2f})")

    with st.expander('Ver linha enviada (debug)'):
        st.write(pd.DataFrame([row]).T)

    st.caption('Obs.: \n- Variáveis numéricas nulas são imputadas com a **mediana**. \n- Variáveis categóricas são imputadas pelo **modo** e codificadas via **One-Hot**. \n- Numéricas são **padronizadas** (z-score). \n- Modelo: **LogisticRegression** (class_weight="balanced").')
