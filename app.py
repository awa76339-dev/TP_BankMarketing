# TP Streamlit : Bank Marketing - Machine Learning
# Lancer avec :  streamlit run app.py

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Les 7 variables explicatives choisies dans le sujet
COL_NUM = ["age", "balance"]
COL_CAT = ["job", "marital", "education", "housing", "loan"]


# ---------------------------------------------------------------
# Chargement des données (mis en cache pour ne pas relire le fichier à chaque clic)
# ---------------------------------------------------------------
@st.cache_data
def charger_donnees(fichier="data/bank-full.csv"):
    return pd.read_csv(fichier, sep=";")  # le séparateur est le point-virgule


# ---------------------------------------------------------------
# Exercice 4 : prétraitement
# ---------------------------------------------------------------
def preparer_donnees(df):
    X = df[COL_NUM + COL_CAT]                    # 1-2. variables explicatives
    y = df["y"].map({"no": 0, "yes": 1})         # 3. cible en 0 / 1
    # 6. séparation train / test (stratify garde la même proportion de "yes" des deux côtés)
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def creer_pretraitement():
    # 4. encodage des catégorielles + 5. normalisation des numériques
    return ColumnTransformer([
        ("num", StandardScaler(), COL_NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore"), COL_CAT),
    ])


# ---------------------------------------------------------------
# Exercice 1 : application et menu
# ---------------------------------------------------------------
st.set_page_config(page_title="Bank Marketing", layout="wide")
st.title("Bank Marketing - Machine Learning")

page = st.sidebar.radio("Navigation", ["Accueil", "Données", "Visualisation",
                                       "Apprentissage", "Évaluation", "Prédiction"])

df = charger_donnees()
X_train, X_test, y_train, y_test = preparer_donnees(df)

# Les modèles entraînés sont gardés ici pour ne pas les perdre en changeant de page
if "modeles" not in st.session_state:
    st.session_state["modeles"] = {}


# ---------------------------------------------------------------
if page == "Accueil":
    st.header("Bienvenue")
    st.write("Application d'analyse et de prédiction des souscriptions bancaires.")
    c1, c2 = st.columns(2)
    c1.metric("Clients", f"{len(df):,}".replace(",", " "))
    c2.metric("Variables retenues", len(COL_NUM + COL_CAT) + 1)  # 7 explicatives + la cible
    st.markdown("Utilisez le **menu à gauche** pour naviguer entre les pages.")


# ---------------------------------------------------------------
# Exercice 2 : exploration des données
# ---------------------------------------------------------------
elif page == "Données":
    st.header("Exploration des données")

    fichier = st.file_uploader("Charger un autre fichier CSV (optionnel)", type="csv")
    if fichier is not None:
        df = pd.read_csv(fichier, sep=";")

    c1, c2, c3 = st.columns(3)
    c1.metric("Lignes", df.shape[0])
    c2.metric("Colonnes", df.shape[1])
    c3.metric("Taux de souscription", f"{(df['y'] == 'yes').mean() * 100:.1f} %")

    st.subheader("Les 10 premières lignes")
    st.dataframe(df.head(10))

    st.subheader("Statistiques descriptives")
    st.dataframe(df.describe())

    st.subheader("Valeurs manquantes")
    st.dataframe(df.isnull().sum().rename("Nb manquants"))

    st.subheader("Filtre sur l'âge")
    age_min, age_max = st.slider("Âge", int(df.age.min()), int(df.age.max()), (25, 60))
    filtre = df[(df.age >= age_min) & (df.age <= age_max)]
    st.write(f"{len(filtre)} clients entre {age_min} et {age_max} ans")
    st.dataframe(filtre)

    st.write("**Variables numériques :**", ", ".join(df.select_dtypes("number").columns))
    st.write("**Variables catégorielles :**", ", ".join(df.select_dtypes("object").columns))


# ---------------------------------------------------------------
# Exercice 3 : visualisation
# ---------------------------------------------------------------
elif page == "Visualisation":
    st.header("Visualisation")

    st.subheader("1. Distribution des souscriptions")
    st.plotly_chart(px.pie(df, names="y", hole=0.5))

    st.subheader("2. Distribution de l'âge des clients")
    st.plotly_chart(px.histogram(df, x="age", nbins=30))

    st.subheader("3. Taux de souscription par profession")
    taux = (df.assign(souscrit=df["y"].map({"no": 0, "yes": 1}))
              .groupby("job")["souscrit"].mean()
              .sort_values(ascending=False) * 100).reset_index()
    st.plotly_chart(px.bar(taux, x="job", y="souscrit", labels={"souscrit": "Taux (%)"}))

    st.subheader("4. Solde bancaire selon la souscription")
    # On limite l'axe pour que les valeurs extrêmes n'écrasent pas les boîtes
    fig = px.box(df, x="y", y="balance", color="y")
    fig.update_yaxes(range=[-2000, 6000])
    st.plotly_chart(fig)


# ---------------------------------------------------------------
# Exercice 5 : apprentissage
# ---------------------------------------------------------------
elif page == "Apprentissage":
    st.header("Configuration de l'apprentissage")

    nom = st.selectbox("Algorithme", ["Régression logistique", "Arbre de décision", "Forêt aléatoire"])

    # Chaque modèle a son hyperparamètre à régler
    if nom == "Régression logistique":
        C = st.slider("C (régularisation)", 0.01, 10.0, 1.0)
        classifieur = LogisticRegression(C=C, max_iter=1000)
    elif nom == "Arbre de décision":
        profondeur = st.slider("max_depth", 1, 20, 5)
        classifieur = DecisionTreeClassifier(max_depth=profondeur, random_state=42)
    else:
        arbres = st.slider("n_estimators (nombre d'arbres)", 10, 300, 100)
        classifieur = RandomForestClassifier(n_estimators=arbres, random_state=42)

    if st.button("Entraîner le modèle"):
        # Le Pipeline enchaîne prétraitement + modèle : le prétraitement
        # n'apprend que sur X_train, puis est réappliqué tel quel sur le test.
        modele = Pipeline([("pretraitement", creer_pretraitement()), ("modele", classifieur)])
        with st.spinner("Entraînement en cours..."):
            modele.fit(X_train, y_train)
        st.session_state["modeles"][nom] = modele
        st.success(f"{nom} entraîné !")

    if st.session_state["modeles"]:
        st.write("Modèles déjà entraînés :", ", ".join(st.session_state["modeles"]))


# ---------------------------------------------------------------
# Exercice 6 : évaluation
# ---------------------------------------------------------------
elif page == "Évaluation":
    st.header("Évaluation des modèles")

    if not st.session_state["modeles"]:
        st.warning("Entraînez d'abord au moins un modèle dans la page Apprentissage.")
    else:
        resultats = []
        for nom, modele in st.session_state["modeles"].items():
            y_pred = modele.predict(X_test)
            resultats.append({
                "Modèle": nom,
                "Accuracy": accuracy_score(y_test, y_pred),
                "Precision": precision_score(y_test, y_pred, zero_division=0),
                "Recall": recall_score(y_test, y_pred),
                "F1-score": f1_score(y_test, y_pred),
            })

            st.subheader(f"Matrice de confusion : {nom}")
            cm = confusion_matrix(y_test, y_pred)
            st.plotly_chart(px.imshow(cm, text_auto=True, x=["Non", "Oui"], y=["Non", "Oui"],
                                      labels={"x": "Classe prédite", "y": "Classe réelle"}))

        tableau = pd.DataFrame(resultats)
        st.subheader("Tableau des résultats")
        st.dataframe(tableau.round(3))

        st.subheader("Comparaison des modèles")
        long = tableau.melt(id_vars="Modèle", var_name="Métrique", value_name="Score")
        st.plotly_chart(px.bar(long, x="Modèle", y="Score", color="Métrique", barmode="group"))


# ---------------------------------------------------------------
# Exercice 7 : prédiction d'un nouveau client
# ---------------------------------------------------------------
elif page == "Prédiction":
    st.header("Prédiction bancaire")

    if not st.session_state["modeles"]:
        st.warning("Entraînez d'abord au moins un modèle dans la page Apprentissage.")
    else:
        nom = st.selectbox("Modèle utilisé", list(st.session_state["modeles"]))

        with st.form("client"):
            c1, c2 = st.columns(2)
            age = c1.number_input("Âge", 18, 100, 35)
            job = c2.selectbox("Profession", sorted(df.job.unique()))
            marital = c1.selectbox("Situation matrimoniale", sorted(df.marital.unique()))
            education = c2.selectbox("Niveau d'études", sorted(df.education.unique()))
            balance = c1.number_input("Solde bancaire (€)", value=2500)
            housing = c2.selectbox("Crédit immobilier", ["no", "yes"])
            loan = c1.selectbox("Prêt personnel", ["no", "yes"])
            valider = st.form_submit_button("Prédire la souscription")

        if valider:
            # Même colonnes que les données d'entraînement
            client = pd.DataFrame([{"age": age, "balance": balance, "job": job, "marital": marital,
                                    "education": education, "housing": housing, "loan": loan}])
            modele = st.session_state["modeles"][nom]
            classe = modele.predict(client)[0]
            proba = modele.predict_proba(client)[0][1]  # probabilité de "yes"

            if classe == 1:
                st.success("Souscription : Oui")
            else:
                st.error("Souscription : Non")
            st.metric("Probabilité de souscription", f"{proba * 100:.0f} %")
            st.progress(float(proba))
