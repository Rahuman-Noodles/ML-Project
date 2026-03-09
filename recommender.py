import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import requests

# ─────────────────────────────────────────────
# LOAD NYC OPEN DATA — DOHMH Restaurant Dataset
# ~200k rows, deduplicated to unique restaurants
# Source: data.cityofnewyork.us (public, no API key)
# ─────────────────────────────────────────────

NYC_CSV_URL = (
    "https://data.cityofnewyork.us/api/views/43nn-pn8j/rows.csv?accessType=DOWNLOAD"
)

def load_nyc_restaurants(max_rows: int = 50000) -> pd.DataFrame:
    """
    Fetch the live NYC DOHMH restaurant inspection CSV.
    Deduplicate by CAMIS (unique restaurant ID) to get one row per restaurant.
    Returns a clean DataFrame with columns needed for recommendation.
    """
    print("Fetching NYC restaurant data from NYC Open Data...")
    df_raw = pd.read_csv(NYC_CSV_URL, nrows=max_rows, low_memory=False)

    # Keep relevant columns
    cols = {
        "CAMIS": "camis",
        "DBA": "name",
        "BORO": "borough",
        "BUILDING": "building",
        "STREET": "street",
        "ZIPCODE": "zipcode",
        "CUISINE DESCRIPTION": "cuisine",
        "SCORE": "score",
        "GRADE": "grade",
        "Latitude": "latitude",
        "Longitude": "longitude",
    }
    df = df_raw[[c for c in cols if c in df_raw.columns]].rename(columns=cols)

    # Deduplicate — keep the most recent (first) record per restaurant
    df = df.drop_duplicates(subset="camis", keep="first").copy()

    # Clean
    df["name"] = df["name"].fillna("Unknown").str.title().str.strip()
    df["cuisine"] = df["cuisine"].fillna("Other").str.strip()
    df["borough"] = df["borough"].fillna("Unknown").str.title().str.strip()
    df["grade"] = df["grade"].fillna("Not Graded").str.strip()
    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0)
    df["zipcode"] = df["zipcode"].fillna("").astype(str).str.strip()
    df["street"] = df["street"].fillna("").str.title().str.strip()
    df["building"] = df["building"].fillna("").astype(str).str.strip()
    df["address"] = (df["building"] + " " + df["street"] + ", " + df["borough"]).str.strip()

    # Reset index
    df = df.reset_index(drop=True)
    print(f"Loaded {len(df):,} unique restaurants.")
    return df


# ─────────────────────────────────────────────
# ML MODEL: TF-IDF on restaurant metadata
# ─────────────────────────────────────────────

def build_feature_matrix(df: pd.DataFrame):
    """Build TF-IDF matrix from name + cuisine + borough + grade."""
    df = df.copy()
    df["corpus"] = (
        df["name"] + " " +
        df["cuisine"] + " " +
        df["borough"] + " " +
        df["grade"]
    )
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=20000)
    tfidf_matrix = vectorizer.fit_transform(df["corpus"])
    return df, vectorizer, tfidf_matrix


def recommend_by_name(query_name: str, df: pd.DataFrame, vectorizer, tfidf_matrix, top_n=5):
    """Recommend restaurants similar to a given name using cosine similarity."""
    query_row = df[df["name"].str.lower() == query_name.lower()]

    if not query_row.empty:
        idx = query_row.index[0]
        query_vec = tfidf_matrix[idx]
    else:
        # Fuzzy: use query as free text
        query_vec = vectorizer.transform([query_name])

    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()

    if not query_row.empty:
        scores[query_row.index[0]] = -1  # exclude exact match

    top_indices = scores.argsort()[::-1][:top_n]
    results = df.iloc[top_indices].copy()
    results["similarity_score"] = scores[top_indices].round(3)
    return results.reset_index(drop=True)


# ─────────────────────────────────────────────
# ML MODEL: ResNet18 image embeddings
# ─────────────────────────────────────────────

def load_resnet():
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model = torch.nn.Sequential(*list(model.children())[:-1])
    model.eval()
    return model


IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def extract_image_embedding(image: Image.Image, model) -> np.ndarray:
    tensor = IMAGE_TRANSFORM(image).unsqueeze(0)
    with torch.no_grad():
        embedding = model(tensor).squeeze().numpy()
    return embedding / np.linalg.norm(embedding)


def build_image_embeddings(df: pd.DataFrame, model) -> dict:
    """
    Simulate image embeddings seeded by restaurant index.
    Replace with real exterior photo embeddings in production.
    """
    embeddings = {}
    for i, row in df.iterrows():
        np.random.seed(i % 99999)
        fake_emb = np.random.randn(512).astype(np.float32)
        embeddings[row["name"]] = fake_emb / np.linalg.norm(fake_emb)
    return embeddings


def recommend_by_image(uploaded_image: Image.Image, model, image_embeddings: dict, df: pd.DataFrame, top_n=5):
    query_emb = extract_image_embedding(uploaded_image, model)
    names = list(image_embeddings.keys())
    emb_matrix = np.stack([image_embeddings[n] for n in names])
    scores = cosine_similarity(query_emb.reshape(1, -1), emb_matrix).flatten()
    top_indices = scores.argsort()[::-1][:top_n]
    top_names = [names[i] for i in top_indices]
    results = df[df["name"].isin(top_names)].copy()
    score_map = {names[i]: round(float(scores[i]), 3) for i in top_indices}
    results["similarity_score"] = results["name"].map(score_map)
    return results.sort_values("similarity_score", ascending=False).reset_index(drop=True)
