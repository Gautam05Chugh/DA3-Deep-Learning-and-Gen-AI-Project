import sys
from pathlib import Path

# Ensure project root is on path so `import src...` works in Streamlit
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import streamlit as st
from PIL import Image

from src.predict import load_model, predict_image
from src.nutrition import NutritionDB
from src.genai import generate_explanation


# -----------------------------
# Page setup 
# -----------------------------
st.set_page_config(page_title="FoodDetect+", page_icon="🍕🌮", layout="centered")

st.markdown(
    """
    <style>
      .block-container { max-width: 760px; padding-top: 1.2rem; padding-bottom: 2rem; }
      .card {
        border: 1px solid rgba(0,0,0,0.08);
        border-radius: 16px;
        padding: 16px 18px;
        margin-bottom: 14px;
        background: rgba(255,255,255,0.02);
      }
      .muted { opacity: 0.75; font-size: 0.95rem; }
      .food-name { font-size: 2.0rem; font-weight: 800; margin-top: 0.2rem; }
      .section-title { font-size: 1.05rem; font-weight: 700; margin-bottom: 0.4rem; }
      hr { margin: 0.8rem 0; opacity: 0.20; }
    </style>
    """,
    unsafe_allow_html=True,
)


def nutri_score_badge(score: str) -> str:
    # Colors roughly matching Nutri-Score style
    colors = {
        "A": "#1E8E3E",  # green
        "B": "#66BB6A",  # light green
        "C": "#FBC02D",  # yellow
        "D": "#FB8C00",  # orange
        "E": "#E53935",  # red
        "N/A": "#9E9E9E"
    }
    score = (score or "N/A").strip().upper()
    bg = colors.get(score, "#9E9E9E")

    return f"""
    <div style="
        display:inline-flex;
        align-items:center;
        gap:10px;
        border:1px solid rgba(0,0,0,0.10);
        border-radius:14px;
        padding:10px 12px;
        margin-top:10px;
    ">
      <div style="font-weight:700;">Nutri-Score</div>
      <div style="
          width:34px; height:34px;
          border-radius:10px;
          display:flex; align-items:center; justify-content:center;
          color:white; font-weight:900;
          background:{bg};
      ">{score}</div>
    </div>
    """


# -----------------------------
# Config
# -----------------------------
MODEL_DIR = "models"
NUTRITION_CSV = "data/nutrition/nutrition.csv"
DEFAULT_THRESHOLD = 0.50


@st.cache_resource
def init():
    model, classes, tf = load_model(MODEL_DIR)
    nutr = NutritionDB(NUTRITION_CSV)
    return model, classes, tf, nutr


model, classes, tf, nutr = init()


# -----------------------------
# Sidebar controls
# -----------------------------
with st.sidebar:
    st.markdown("### Settings")
    threshold = st.slider("Minimum confidence", 0.10, 0.90, DEFAULT_THRESHOLD, 0.05)
    st.caption("If confidence is below this value, the app will not show a prediction.")

    st.markdown("---")
    st.markdown("### GenAI (Offline)")
    model_name = st.text_input("Ollama model", value="phi3:mini")
    st.caption("Requires Ollama installed and the model pulled locally.")


# -----------------------------
# Header
# -----------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown("## 🍕🌮 FoodDetect+")
st.markdown('<div class="muted">Upload a meal photo → detect dish → show nutrition (per 100g) → ask questions.</div>', unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Upload
# -----------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">Upload image</div>', unsafe_allow_html=True)
img_file = st.file_uploader("", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
st.markdown('<div class="muted">Tip: Use a clear, well-lit, close-up image for best results.</div>', unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)

if not img_file:
    st.stop()

image = Image.open(img_file).convert("RGB")

st.markdown('<div class="card">', unsafe_allow_html=True)
st.image(image, use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Prediction (confidence gate)
# -----------------------------
topk = predict_image(model, classes, tf, image, topk=5)
pred_label, pred_prob = topk[0]

if pred_prob < threshold:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Food</div>', unsafe_allow_html=True)
    st.warning(f"Low confidence (< {int(threshold * 100)}%). Please try a clearer image or Food not found in the nutrition dataset..")
    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

final_label = pred_label  # show only dish name (as requested)


# -----------------------------
# Food result (only name)
# -----------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">Food</div>', unsafe_allow_html=True)
st.markdown(f'<div class="food-name">{final_label}</div>', unsafe_allow_html=True)
st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# Nutrition (2 decimals) + Nutri-Score
# -----------------------------
nutrition = nutr.lookup(final_label)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">Nutrition (per 100g)</div>', unsafe_allow_html=True)

if nutrition:
    st.table({
        "Calories (kcal)": [f"{nutrition['calories_100g']:.2f}"],
        "Protein (g)": [f"{nutrition['protein_g']:.2f}"],
        "Total Fat (g)": [f"{nutrition['fat_g']:.2f}"],
        "Carbs (g)": [f"{nutrition['carbs_g']:.2f}"],
        "Cholesterol (mg)": [f"{nutrition['cholesterol_mg']:.2f}"],
        "Sodium (mg)": [f"{nutrition['sodium_mg']:.2f}"],
    })

    # Show Nutri-Score badge (A–E)
    st.markdown(nutri_score_badge(nutrition.get("nutri_score", "N/A")), unsafe_allow_html=True)

    st.markdown('<div class="muted">Values are approximate and can vary by recipe and ingredients.</div>', unsafe_allow_html=True)
else:
    st.warning("Nutrition not found for this dish in your CSV.")
    st.markdown('<div class="muted">Check that Food_Item matches the dataset folder name (underscores/spaces).</div>', unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)


# -----------------------------
# GenAI Q&A (Ollama via your genai.py)
# -----------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.markdown('<div class="section-title">Ask about this dish</div>', unsafe_allow_html=True)

question = st.text_input(
    "",
    placeholder="e.g., Suggest a healthier alternative or a balanced meal pairing.",
    label_visibility="collapsed",
)

col1, col2 = st.columns([1, 1])
with col1:
    ask_btn = st.button("Ask", use_container_width=True)
with col2:
    default_btn = st.button("Use default prompt", use_container_width=True)

if ask_btn or default_btn:
    q = (question or "").strip()
    if default_btn or not q:
        q = "Explain this food, summarize nutrition, and suggest a healthier alternative."

    with st.spinner("Generating..."):
        # Map new nutrition keys -> what your existing genai.py expects
        mapped = None
        if nutrition:
            mapped = {
                "serving_size_g": 100.0,
                "calories_kcal": nutrition["calories_100g"],
                "protein_g": nutrition["protein_g"],
                "fat_g": nutrition["fat_g"],
                "carbs_g": nutrition["carbs_g"],
            }

        answer = generate_explanation(
            food_label=final_label,
            nutrition=mapped,
            user_question=q,
            model_name=model_name,
        )

    st.markdown("**Answer**")
    st.write(answer)

st.markdown("</div>", unsafe_allow_html=True)
