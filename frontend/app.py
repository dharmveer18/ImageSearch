import sys
import os
import tempfile

_POC_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, _POC_ROOT)

import streamlit as st
from PIL import Image
from backend.search import search_images, search_by_image, generate_full_report

# Page Config
st.set_page_config(layout="wide")
st.title("iART Inspired Image Search")

# ── Search inputs ─────────────────────────────────────────────────────────────
query      = st.text_input("Search by text...", placeholder="e.g., A minimalist oil painting")
uploaded   = st.file_uploader("…or search by image", type=["jpg", "jpeg", "png", "webp"])

results = None

if uploaded:
    # Save upload to a temp file so SigLIP can open it from disk
    suffix = os.path.splitext(uploaded.name)[-1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name
    st.image(Image.open(tmp_path), caption="Query image", width=200)
    results = search_by_image(tmp_path)

elif query:
    results = search_images(query)

# ── Display Results ───────────────────────────────────────────────────────────
if results:
    cols = st.columns(3)
    for i, col in enumerate(cols):
        with col:
            img_path = results['uris'][0][i]
            if not os.path.isabs(img_path):
                img_path = os.path.join(_POC_ROOT, img_path)
            score = 1 - results['distances'][0][i]

            st.image(img_path, use_container_width=True)
            st.write(f"**Match:** {score:.2%}")

            with st.expander("Why did AI choose this?"):
                exp = results.get("explanations", [[]])[i]
                if exp:
                    for concept, score_c in exp:
                        score_str = f" ({score_c:.0%})" if isinstance(score_c, float) else ""
                        st.write(f"• {concept}{score_str}")
                else:
                    st.write("No explanation available.")

                # Heatmap: show WHERE in the image the query matched
                label = query if query else "uploaded image"
                fig = generate_full_report(label, img_path)
                st.pyplot(fig)