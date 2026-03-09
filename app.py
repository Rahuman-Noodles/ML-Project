import streamlit as st
from PIL import Image
from recommender import (
    load_nyc_restaurants,
    build_feature_matrix,
    recommend_by_name,
    recommend_by_image,
    load_resnet,
    build_image_embeddings,
)

st.set_page_config(page_title="🍽️ NYC Restaurant Recommender", page_icon="🍽️", layout="wide")

st.title("🍽️ NYC Restaurant Recommender")
st.markdown(
    "Powered by **200,000+ real NYC restaurants** from NYC Open Data (DOHMH). "
    "Search by name or upload a restaurant photo to find similar spots."
)

# ─────────────────────────────────────────────
# CACHE: Load data + train models once
# ─────────────────────────────────────────────

@st.cache_data(show_spinner="📡 Fetching live NYC restaurant data...")
def get_restaurant_data():
    return load_nyc_restaurants(max_rows=50000)

@st.cache_resource(show_spinner="🤖 Training TF-IDF recommendation model...")
def get_text_model(df):
    return build_feature_matrix(df)

@st.cache_resource(show_spinner="🖼️ Loading ResNet18 image model...")
def get_image_model(df):
    model = load_resnet()
    embeddings = build_image_embeddings(df, model)
    return model, embeddings

df = get_restaurant_data()
df_model, vectorizer, tfidf_matrix = get_text_model(df)
resnet_model, image_embeddings = get_image_model(df)


# ─────────────────────────────────────────────
# SHARED DISPLAY
# ─────────────────────────────────────────────

def display_results(results):
    for i, row in results.iterrows():
        with st.container():
            col_num, col_info, col_score = st.columns([0.5, 5, 1.5])
            with col_num:
                st.markdown(f"### {i + 1}")
            with col_info:
                st.markdown(f"**{row['name']}**")
                st.caption(
                    f"🍴 {row['cuisine']}  |  📍 {row.get('address', row.get('borough', ''))}  "
                    f"|  🏆 Grade: {row['grade']}  |  📊 Score: {int(row['score'])}"
                )
            with col_score:
                score_pct = int(row["similarity_score"] * 100)
                st.metric("Match", f"{score_pct}%")
            st.divider()


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────

with st.sidebar:
    st.header("⚙️ Filters & Settings")
    top_n = st.slider("Number of recommendations", 1, 15, 5)

    boroughs = ["All"] + sorted(df["borough"].dropna().unique().tolist())
    selected_borough = st.selectbox("Filter by Borough", boroughs)

    cuisines = ["All"] + sorted(df["cuisine"].dropna().unique().tolist())
    selected_cuisine = st.selectbox("Filter by Cuisine", cuisines)

    grades = ["All"] + sorted(df["grade"].dropna().unique().tolist())
    selected_grade = st.selectbox("Min Grade", grades)

    st.markdown("---")
    st.metric("Total Restaurants Loaded", f"{len(df):,}")
    st.caption("Source: NYC DOHMH via NYC Open Data")


def apply_filters(results):
    if selected_borough != "All":
        results = results[results["borough"] == selected_borough]
    if selected_cuisine != "All":
        results = results[results["cuisine"] == selected_cuisine]
    if selected_grade != "All":
        results = results[results["grade"] == selected_grade]
    return results.head(top_n).reset_index(drop=True)


# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────

tab1, tab2 = st.tabs(["🔤 Search by Name", "📷 Search by Image"])

with tab1:
    st.subheader("Enter a restaurant name")
    col1, col2 = st.columns([3, 1])
    with col1:
        name_input = st.text_input(
            "Name", placeholder="e.g. Nobu, Shake Shack, Joe's Pizza...",
            label_visibility="collapsed"
        )
    with col2:
        search_btn = st.button("Find Similar 🔍", use_container_width=True)

    if search_btn and name_input:
        with st.spinner("Finding similar restaurants..."):
            raw = recommend_by_name(name_input, df_model, vectorizer, tfidf_matrix, top_n=top_n * 3)
            results = apply_filters(raw)
        if results.empty:
            st.warning("No results matched your filters. Try loosening them.")
        else:
            st.success(f"Top {len(results)} restaurants similar to **{name_input}**")
            display_results(results)
    elif search_btn:
        st.warning("Please enter a restaurant name.")

with tab2:
    st.subheader("Upload a photo of a restaurant exterior")
    uploaded_file = st.file_uploader(
        "Image", type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        col_img, col_res = st.columns([1, 2])
        with col_img:
            st.image(image, caption="Your uploaded restaurant", use_container_width=True)
        with col_res:
            with st.spinner("Extracting visual features with ResNet18..."):
                raw = recommend_by_image(image, resnet_model, image_embeddings, df_model, top_n=top_n * 3)
                results = apply_filters(raw)
            if results.empty:
                st.warning("No results matched your filters. Try loosening them.")
            else:
                st.success(f"Top {len(results)} visually similar restaurants")
                display_results(results)
