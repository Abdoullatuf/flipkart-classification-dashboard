import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import re
import warnings
warnings.filterwarnings("ignore")

# ── CONFIG ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Classification Produits Flipkart",
    page_icon="🏷️",
    layout="wide"
)

# ── CHARGEMENT & PRÉPARATION ─────────────────────────────────────────
@st.cache_data
def load_and_prepare():
    df = pd.read_csv("data/flipkart_com-ecommerce_sample.csv")

    # Extraire la catégorie principale depuis product_category_tree
    # Exemple : '["Clothing >> T-Shirts >> ..."]' → 'Clothing'
    def extract_category(tree):
        try:
            return tree.split(">>")[0].strip().replace('["', '').replace('"', '')
        except:
            return "Unknown"

    df["category"] = df["product_category_tree"].apply(extract_category)

    # Garder les colonnes utiles et supprimer les lignes vides
    df = df[["product_name", "description", "category", "image"]].dropna()

    # Garder uniquement les catégories avec au moins 15 produits
    counts = df["category"].value_counts()
    df = df[df["category"].isin(counts[counts >= 15].index)]

    return df

@st.cache_resource
def train_model(df):
    # Combiner nom + description pour le texte
    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    df = df.copy()
    df["text"] = (df["product_name"] + " " + df["description"].fillna("")).apply(clean_text)

    # Encoder les catégories
    le = LabelEncoder()
    df["label"] = le.fit_transform(df["category"])

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    # TF-IDF
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec  = tfidf.transform(X_test)

    # Modèle
    clf = LogisticRegression(max_iter=300, random_state=42)
    clf.fit(X_train_vec, y_train)

    # Évaluation
    y_pred = clf.predict(X_test_vec)
    accuracy = (y_pred == y_test).mean()
    report = classification_report(y_test, y_pred,
                                   target_names=le.classes_, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    return clf, tfidf, le, accuracy, report, cm, X_test, y_test, y_pred

# ── CHARGEMENT ───────────────────────────────────────────────────────
with st.spinner("Chargement des données..."):
    df = load_and_prepare()

with st.spinner("Entraînement du modèle NLP..."):
    clf, tfidf, le, accuracy, report, cm, X_test, y_test, y_pred = train_model(df)

# ── EN-TÊTE ──────────────────────────────────────────────────────────
st.title("🏷️ Classification Automatique de Produits — Flipkart")
st.markdown("""
Démonstration de classification automatique de produits e-commerce par **analyse de texte (NLP)**.
Le modèle prédit la **catégorie** d'un produit à partir de son nom et de sa description.
""")
st.divider()

# ── KPIs ─────────────────────────────────────────────────────────────
st.subheader("📊 Vue d'ensemble du dataset")
k1, k2, k3, k4 = st.columns(4)
k1.metric("📦 Produits", f"{len(df):,}")
k2.metric("🗂️ Catégories", df["category"].nunique())
k3.metric("🎯 Accuracy NLP", f"{accuracy:.1%}")
k4.metric("📐 Features TF-IDF", "5 000")
st.divider()

# ── DISTRIBUTION DES CATÉGORIES ───────────────────────────────────────
st.subheader("📂 Distribution des catégories")
cat_counts = df["category"].value_counts().reset_index()
cat_counts.columns = ["Catégorie", "Nombre de produits"]
fig_cat = px.bar(
    cat_counts, x="Catégorie", y="Nombre de produits",
    color="Nombre de produits", color_continuous_scale="Blues",
    title="Nombre de produits par catégorie"
)
fig_cat.update_layout(xaxis_tickangle=-45, height=450)
st.plotly_chart(fig_cat, use_container_width=True)
st.divider()

# ── MATRICE DE CONFUSION ──────────────────────────────────────────────
st.subheader("🔢 Matrice de confusion")
fig_cm = px.imshow(
    cm,
    labels=dict(x="Prédit", y="Réel", color="Nb"),
    x=le.classes_, y=le.classes_,
    color_continuous_scale="Blues",
    title="Matrice de confusion — Test set",
    text_auto=True
)
fig_cm.update_layout(height=600, xaxis_tickangle=-45)
st.plotly_chart(fig_cm, use_container_width=True)
st.divider()

# ── RAPPORT DE CLASSIFICATION ─────────────────────────────────────────
st.subheader("📋 Rapport de classification par catégorie")
report_df = pd.DataFrame(report).T.drop(["accuracy", "macro avg", "weighted avg"])
report_df = report_df[["precision", "recall", "f1-score", "support"]].round(3)
report_df.index.name = "Catégorie"

st.dataframe(
    report_df.style.background_gradient(cmap="RdYlGn", subset=["precision","recall","f1-score"]),
    use_container_width=True
)
st.divider()

# ── DÉMO INTERACTIVE ──────────────────────────────────────────────────
st.subheader("🧪 Démo — Classifiez un produit")
st.markdown("Entrez le nom et la description d'un produit et le modèle prédit sa catégorie.")

col_in, col_out = st.columns([2, 1])

with col_in:
    product_name = st.text_input(
        "Nom du produit",
        placeholder="Ex: Samsung Galaxy S23 Ultra Smartphone 256GB"
    )
    product_desc = st.text_area(
        "Description",
        placeholder="Ex: Latest Samsung flagship with 200MP camera...",
        height=120
    )
    predict_btn = st.button("🔍 Prédire la catégorie", type="primary")

with col_out:
    if predict_btn and product_name:
        text = re.sub(r"[^a-z0-9\s]", " ",
                      (product_name + " " + product_desc).lower())
        vec   = tfidf.transform([text])
        proba = clf.predict_proba(vec)[0]
        top3  = np.argsort(proba)[::-1][:3]

        st.markdown("**Résultat :**")
        for i, idx in enumerate(top3):
            cat   = le.classes_[idx]
            score = proba[idx]
            color = "🥇" if i == 0 else "🥈" if i == 1 else "🥉"
            st.markdown(f"{color} **{cat}** — {score:.1%}")

        # Barre de confiance
        fig_proba = px.bar(
            x=[le.classes_[i] for i in top3],
            y=[proba[i] for i in top3],
            labels={"x": "Catégorie", "y": "Confiance"},
            color=[proba[i] for i in top3],
            color_continuous_scale="Blues",
            title="Top 3 catégories prédites"
        )
        st.plotly_chart(fig_proba, use_container_width=True)

# ── FOOTER ────────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align:center; color:#888; padding:20px 0;">
    <p>Développé par <strong>Abdoullatuf Maoulida</strong> — Data Scientist</p>
    <p>
        <a href="https://github.com/Abdoullatuf" target="_blank">GitHub</a> |
        <a href="https://www.linkedin.com/in/a-maoulida" target="_blank">LinkedIn</a> |
        <a href="https://abdoullatuf.github.io" target="_blank">Portfolio</a>
    </p>
</div>
""", unsafe_allow_html=True)
