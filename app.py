import hashlib
import subprocess
import tempfile
from pathlib import Path

import clip
import faiss
import numpy as np
import requests
import streamlit as st
import torch
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
APP_IDS_PATH = DATA_DIR / "app_ids.txt"
IMAGE_FEATURES_PATH = DATA_DIR / "image_features.npy"
DATA_FILES = (
    (
        APP_IDS_PATH,
        "1iNgl_3AJotauknzb-La9Dsw8h3I7QQYh",
        "6186ed5a2f2864ee722f9de9e6c3c51e1313d8d604454a8e24915109f4f530c8",
    ),
    (
        IMAGE_FEATURES_PATH,
        "1sqtttJ4eghHY4PicSy5uCHhniyfFLLpv",
        "45df3493a341187aa7ebe45b3ad0e4889fb69cb22d81247ec636c4535feed9fe",
    ),
)
MODEL_NAME = "ViT-B/32"
DOWNLOAD_TIMEOUT_SECONDS = 120
IMAGE_REQUEST_TIMEOUT_SECONDS = 10


@st.cache_resource
def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


@st.cache_resource
def get_model():
    return clip.load(MODEL_NAME, device=get_device())


def get_file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(path, file_id, expected_sha256):
    if path.exists() and get_file_sha256(path) == expected_sha256:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=f".{path.name}.") as temp_dir:
        temp_path = Path(temp_dir) / path.name
        subprocess.run(
            ["gdown", file_id, "-O", str(temp_path)],
            check=True,
            timeout=DOWNLOAD_TIMEOUT_SECONDS,
        )
        if get_file_sha256(temp_path) != expected_sha256:
            raise ValueError(f"Checksum mismatch for {path.name}; please try again.")
        temp_path.replace(path)


@st.cache_data
def download_data():
    for path, file_id, expected_sha256 in DATA_FILES:
        download_file(path, file_id, expected_sha256)


@st.cache_data
def get_app_ids():
    with APP_IDS_PATH.open("r", encoding="utf-8") as file:
        return [int(line.strip()) for line in file.readlines()]


@st.cache_data
def get_image_features():
    return np.load(IMAGE_FEATURES_PATH)


@st.cache_resource
def build_index(features):
    xb = np.array(features, dtype="float32", order="C", copy=True)
    if xb.ndim != 2 or xb.shape[0] == 0:
        raise ValueError("Image features must be a non-empty 2D array.")
    faiss.normalize_L2(xb)
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)
    return index


def get_url(app_id):
    return f"https://cdn.cloudflare.steamstatic.com/steam/apps/{app_id}/library_600x900.jpg"


def load_image_from_url(url):
    with requests.get(
        url=url,
        stream=True,
        timeout=IMAGE_REQUEST_TIMEOUT_SECONDS,
    ) as response:
        response.raise_for_status()
        with Image.open(response.raw) as image:
            return image.convert("RGB")


def match_features(query_features, index, num_matches):
    num_matches = min(max(int(num_matches), 0), index.ntotal)
    if num_matches == 0:
        return []

    xq = np.array(query_features, dtype="float32", order="C", copy=True)
    faiss.normalize_L2(xq)
    _, indices = index.search(xq, num_matches)
    ids = get_app_ids()
    return [ids[i] for i in indices[0] if 0 <= i < len(ids)]


def match_text(text_query, index, num_matches, model):
    text_query = text_query.strip()
    if not text_query:
        raise ValueError("Search query cannot be empty.")

    text_input = clip.tokenize(text_query).to(get_device())
    with torch.no_grad():
        text_features = model.encode_text(text_input)
    return match_features(text_features.cpu().numpy(), index, num_matches)


def match_image(image_query, index, num_matches, model, preprocess):
    image_input = preprocess(image_query).unsqueeze(0).to(get_device())
    with torch.no_grad():
        image_features = model.encode_image(image_input)
    return match_features(image_features.cpu().numpy(), index, num_matches)


def show_image_grid(ids, num_cols=6):
    cols = st.columns(num_cols)
    for i, app_id in enumerate(ids):
        with cols[i % num_cols]:
            try:
                img = load_image_from_url(get_url(app_id))
                st.image(img, caption=f"appID: {app_id}", use_container_width=True)
            except (requests.RequestException, OSError):
                st.write(f"appID: {app_id} (image unavailable)")


def main():
    st.set_page_config(page_title="Steam Image Search", page_icon="🎮", layout="wide")
    st.title("🎮 Steam Image Search")
    st.markdown("Search for Steam game images using natural language or image queries.")

    download_data()
    model, preprocess = get_model()
    index = build_index(get_image_features())

    tab1, tab2 = st.tabs(["🔍 Text Search", "🖼️ Reverse Image Search"])

    with tab1:
        st.header("Search by text")
        query = st.text_input("Enter your query:", value="A dog plays with a cat")
        num_matches = st.slider("Number of results", min_value=4, max_value=48, value=24, step=4)
        if st.button("Search", type="primary"):
            if not query.strip():
                st.warning("Enter a search query.")
            else:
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
        num_matches_img = st.slider(
            "Number of results",
            min_value=4,
            max_value=48,
            value=24,
            step=4,
            key="img_slider",
        )
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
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
