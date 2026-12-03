import streamlit as st
import torch
import clip
import faiss
import numpy as np
from PIL import Image
import requests
from pathlib import Path
import subprocess

st.set_page_config(page_title="Steam Image Search", page_icon="🎮", layout="wide")


@st.cache_resource
def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def get_model():
    model, _ = clip.load("ViT-B/32", device=get_device())
    return model


@st.cache_resource
def get_preprocess():
    _, preprocess = clip.load("ViT-B/32", device=get_device())
    return preprocess


@st.cache_data
def download_data():
    if not Path("app_ids.txt").exists():
        subprocess.run(["gdown", "--id", "1iNgl_3AJotauknzb-La9Dsw8h3I7QQYh", "-O", "app_ids.txt"], check=True)
    if not Path("image_features.npy").exists():
        subprocess.run(["gdown", "--id", "1sqtttJ4eghHY4PicSy5uCHhniyfFLLpv", "-O", "image_features.npy"], check=True)


@st.cache_data
def get_app_ids():
    with open("app_ids.txt", "r") as f:
        return [int(line.strip()) for line in f.readlines()]


@st.cache_data
def get_image_features():
    return np.load("image_features.npy")


@st.cache_resource
def build_index(features):
    xb = features.astype("float32")
    faiss.normalize_L2(xb)
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)
    return index


def get_url(app_id):
    return f"https://cdn.cloudflare.steamstatic.com/steam/apps/{app_id}/library_600x900.jpg"


def load_image_from_url(url):
    return Image.open(requests.get(url=url, stream=True).raw)


def match_text(text_query, index, num_matches, model):
    text_input = clip.tokenize(text_query).to(get_device())
    with torch.no_grad():
        text_features = model.encode_text(text_input)
    xq = text_features.cpu().numpy().astype("float32")
    faiss.normalize_L2(xq)
    _, I = index.search(xq, num_matches)
    ids = get_app_ids()
    return [ids[i] for i in I[0]]


def match_image(image_query, index, num_matches, model, preprocess):
    image_input = preprocess(image_query).unsqueeze(0).to(get_device())
    with torch.no_grad():
        image_features = model.encode_image(image_input)
    xq = image_features.cpu().numpy().astype("float32")
    faiss.normalize_L2(xq)
    _, I = index.search(xq, num_matches)
    ids = get_app_ids()
    return [ids[i] for i in I[0]]


def show_image_grid(ids, num_cols=6):
    num_rows = (len(ids) + num_cols - 1) // num_cols
    cols = st.columns(num_cols)
    for i, app_id in enumerate(ids):
        with cols[i % num_cols]:
            try:
                img = load_image_from_url(get_url(app_id))
                st.image(img, caption=f"appID: {app_id}", use_container_width=True)
            except Exception:
                st.write(f"appID: {app_id} (image unavailable)")


def main():
    st.title("🎮 Steam Image Search")
    st.markdown("Search for Steam game images using natural language or image queries.")

    download_data()
    model = get_model()
    preprocess = get_preprocess()
    index = build_index(get_image_features())

    tab1, tab2 = st.tabs(["🔍 Text Search", "🖼️ Reverse Image Search"])

    with tab1:
        st.header("Search by text")
        query = st.text_input("Enter your query:", value="A dog plays with a cat")
        num_matches = st.slider("Number of results", min_value=4, max_value=48, value=24, step=4)
        if st.button("Search", type="primary"):
            with st.spinner("Searching..."):
                ids = match_text(query, index, num_matches, model)
            st.success(f"Found {len(ids)} results for: '{query}'")
            show_image_grid(ids)
            st.download_button(
                label="Download results as CSV",
                data="\n".join(f"{i+1},{app_id},{get_url(app_id)}" for i, app_id in enumerate(ids)),
                file_name="results.csv",
                mime="text/csv",
            )

    with tab2:
        st.header("Search by image")
        uploaded_file = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
        num_matches_img = st.slider("Number of results", min_value=4, max_value=48, value=24, step=4, key="img_slider")
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Query image", width=200)
            if st.button("Search", type="primary", key="img_search"):
                with st.spinner("Searching..."):
                    ids = match_image(image, index, num_matches_img, model, preprocess)
                st.success(f"Found {len(ids)} similar games")
                show_image_grid(ids)
                st.download_button(
                    label="Download results as CSV",
                    data="\n".join(f"{i+1},{app_id},{get_url(app_id)}" for i, app_id in enumerate(ids)),
                    file_name="reverse_results.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
