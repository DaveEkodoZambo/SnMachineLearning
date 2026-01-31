# Importation des bibliotheques de bases
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor


# Titre de la page
st.set_page_config(
    page_title="Prediction du prix Via Housing", 
    layout="wide"
)

# css global sur ma page
st.markdown("""
<style>

/* Fond degrade sombre et texte gris clair */
.stApp {
    background: linear-gradient(135deg, #0f172a, #020617);
    color: #e5e7eb;
}

/* Titres */
h1 {
    color: #f9fafb !important;      
    font-size: 38px !important;       
    font-weight: 900 !important;   
}

h2, h3 {
    color: #e5e7eb;      
}

/* Side bar */
section[data-testid="stSidebar"] {
    background-color: #020617; 
    border-right: 1px solid #1f2937; 
}

/* Tableau de donnees */
[data-testid="stDataFrame"] {
    background-color: #020617;
    border-radius: 10px;    
}

/* Input de ssais */
input {
    background-color: #020617 !important;
    color: #f9fafb !important;            
    border: 1px solid #1f2937 !important;
    border-radius: 8px !important;        
}

/* Bouton de prediction */
.stButton > button {
    background-color: #ef4444; 
    color: white;             
    font-size: 16px;           
    padding: 10px 22px;        
    border-radius: 8px;        
    border: none;              
}

.stButton > button:hover {
    background-color: #dc2626;
}

/* cartes html */
.card {
    background-color: #020617;
    padding: 25px;
    border-radius: 12px;
    box-shadow: 0 0 0 1px #1f2937;
}

.metric-value {
    font-size: 36px;
    font-weight: 700;
    color: #f9fafb;
}

.metric-label {
    color: #9ca3af;
    font-size: 14px;
}

</style>
""", unsafe_allow_html=True)


# Titre de l'app
st.markdown("""
<div class="card">
    <h1>Prédiction du prix des maisons via Xgboost</h1>
    <p><b>Dataset :</b> Housing_clean.csv<br>
    <b>Modèle :</b> XGBoost</p>
</div>
""", unsafe_allow_html=True)


# Mise en cache pour eviter de recharger le fichier à chaque rafraîchissement
@st.cache_data
def load_data():
    return pd.read_csv("Housing_clean.csv")

# importation du dataset
data = load_data()

# observation 5 premieres lignes
st.subheader(" Apercu du dataset nettoyé")
st.dataframe(data.head())


# variables explicatives
X = data.drop("price", axis=1)

# variable cible
y = data["price"]


# Division en train et test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

st.sidebar.header(" Paramètres du modèle XGBoost")

# nombre d'arbres
n_estimators = st.sidebar.slider("n_estimators", 100, 600, 300, step=50)

# profondeur maximale
max_depth = st.sidebar.slider("max_depth", 2, 10, 5)

# taux d'apprentissage
rate = st.sidebar.slider("Rate", 0.01, 0.3, 0.05)


# entrainement du modele
@st.cache_resource
def train_model(X_train, y_train, n_estimators, max_depth, rate):
    model = XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=rate,
        random_state=42
    )
    model.fit(X_train, y_train)
    return model


# Entraînement
with st.spinner("Entrainement du modèle en cours ..."):
    model = train_model(
        X_train, y_train,
        n_estimators, max_depth, rate
    )

# Predictions sur les donnees de test
y_pred = model.predict(X_test)

# Calcul des metriques
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)


# affichage
st.markdown("""
<div class="card">
    <h2>Evaluation du modèle</h2>
</div>
""", unsafe_allow_html=True)

st.markdown(f"""
<div style="display:flex; gap:20px; margin-top:20px;">
    <div class="card" style="flex:1;">
        <div class="metric-label">RMSE</div>
        <div class="metric-value">{rmse:.2f}</div>
    </div>
    <div class="card" style="flex:1;">
        <div class="metric-label">R^2 Score</div>
        <div class="metric-value">{r2:.2f}</div>
    </div>
</div>
""", unsafe_allow_html=True)


# Importance des variables
st.markdown("""
<div class="card" style="margin-top:30px;">
    <h2>Importance des variables</h2>
</div>
""", unsafe_allow_html=True)

fig, ax = plt.subplots(figsize=(8, 6))
sns.barplot(
    x=model.feature_importances_,
    y=X.columns,
    ax=ax,
    palette="Reds_r"
)
plt.title("Importance des variables")
st.pyplot(fig)


# Prediction des utilisatuers
st.markdown("""
<div class="card" style="margin-top:30px;">
    <h2>Prediction du prix d'une maison</h2>
</div>
""", unsafe_allow_html=True)

# Dictionnaire pour stocker les entrees utilisateur
user_input = {}

# Creation dynamique des champs
for col in X.columns:
    user_input[col] = st.number_input(
        col,
        value=float(X[col].mean())
    )

# transformation en DataFrame
input_df = pd.DataFrame([user_input])

# bouton de prediction
if st.button("Prédire le prix"):
    prediction = model.predict(input_df)[0]
    st.markdown(f"""
    <div class="card" style="margin-top:20px; border-left:5px solid #22c55e;">
        <h3>Resultat de la prediction</h3>
        <p style="font-size:24px; color:#a7f3d0;">
            Prix estime : {prediction:,.2f}
        </p>
    </div>
    """, unsafe_allow_html=True)
