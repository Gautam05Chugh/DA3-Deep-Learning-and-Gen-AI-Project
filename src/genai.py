import subprocess
from typing import Optional, Dict

# ----------------------------
# 1) Small dish knowledge base
# ----------------------------
# Add more dishes over time. If a dish isn't present, the model still answers using nutrition.
DISH_KB: Dict[str, Dict[str, str]] = {
    "biryani": {
        "description": "A fragrant rice dish cooked with spices and meat or vegetables, typically served with raita.",
        "ingredients": "basmati rice, spices (garam masala), onions, yogurt, meat/vegetables, ghee/oil",
        "healthier": "Use less oil/ghee, add more vegetables, choose lean protein, pair with salad/raita, control portion size.",
        "pairing": "raita + salad; avoid sugary drinks; add a side of vegetables."
    },
    "butter_chicken": {
        "description": "A creamy tomato-based curry with chicken, often rich due to butter/cream.",
        "ingredients": "chicken, tomato gravy, butter/cream, spices",
        "healthier": "Use low-fat yogurt instead of cream, reduce butter, add more tomato/onion base, pair with whole wheat roti.",
        "pairing": "whole wheat roti + salad; limit naan if watching calories."
    },
    "chana_masala": {
        "description": "A spiced chickpea curry that can be high in fiber and protein.",
        "ingredients": "chickpeas, onion, tomato, spices",
        "healthier": "Use less oil; add vegetables; pair with brown rice or roti; watch portion of rice.",
        "pairing": "salad + roti; good as a balanced meal with vegetables."
    },
    "dal_makhani": {
        "description": "A lentil dish simmered slowly; often creamy depending on recipe.",
        "ingredients": "urad dal, rajma, spices, butter/cream (optional)",
        "healthier": "Reduce butter/cream; use more lentils; add side salad; prefer roti over naan.",
        "pairing": "roti + cucumber salad; keep portions moderate."
    },
    "poha": {
        "description": "A light flattened-rice breakfast dish with onions, peanuts, and spices.",
        "ingredients": "flattened rice, onion, peanuts, mustard seeds, curry leaves",
        "healthier": "Reduce peanuts if needed; add peas/veggies; avoid excess oil; add sprouts for protein.",
        "pairing": "curd + fruit; good breakfast option."
    },
    "naan": {
        "description": "Soft leavened flatbread, often made with refined flour.",
        "ingredients": "refined flour, yogurt, yeast, butter",
        "healthier": "Switch to whole wheat roti/chapati; if eating naan, keep portion small and avoid butter topping.",
        "pairing": "pair with protein-rich curry and salad; avoid doubling carbs."
    },
    "gulab_jamun": {
        "description": "A deep-fried milk-solid dessert soaked in sugar syrup.",
        "ingredients": "khoya/milk solids, flour, sugar syrup, ghee/oil",
        "healthier": "Limit portion; choose smaller piece; balance with lighter meals that day; avoid frequent intake.",
        "pairing": "have after a high-fiber meal; avoid sugary drinks."
    },
    # You can keep adding mappings. Even 15–25 popular dishes is already very “realistic”.
}

# ----------------------------
# 2) Utilities
# ----------------------------
def _norm(s: str) -> str:
    return str(s).strip().lower().replace("-", "_").replace(" ", "_")

def _ollama_available() -> bool:
    try:
        r = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
        return r.returncode == 0
    except Exception:
        return False

def _nutrition_text(nutrition: Optional[Dict]) -> str:
    if not nutrition:
        return "Nutrition: not found in the local nutrition table."
    return (
        f"Nutrition per {nutrition.get('serving_size_g',100)}g:\n"
        f"- Calories: {nutrition.get('calories_kcal', 0):.2f} kcal\n"
        f"- Protein: {nutrition.get('protein_g', 0):.2f} g\n"
        f"- Fat: {nutrition.get('fat_g', 0):.2f} g\n"
        f"- Carbs: {nutrition.get('carbs_g', 0):.2f} g\n"
    )

def _dish_context(food_label: str) -> str:
    key = _norm(food_label)
    info = DISH_KB.get(key)
    if not info:
        return "Dish context: Not available in the local dish knowledge base."
    return (
        "Dish context:\n"
        f"- Description: {info.get('description','')}\n"
        f"- Typical ingredients: {info.get('ingredients','')}\n"
        f"- Healthier alternative: {info.get('healthier','')}\n"
        f"- Pairing suggestion: {info.get('pairing','')}\n"
    )

def _intent_hints(question: str) -> str:
    q = (question or "").lower()
    hints = []
    if any(k in q for k in ["calorie", "kcal", "weight loss", "cutting"]):
        hints.append("Focus on calorie control and portion size.")
    if any(k in q for k in ["protein", "gym", "muscle", "bulking"]):
        hints.append("Focus on protein and balanced macros.")
    if any(k in q for k in ["diabetes", "sugar", "blood sugar"]):
        hints.append("Focus on carbs, fiber, and avoiding sugary add-ons.")
    if any(k in q for k in ["cholesterol", "heart", "bp", "blood pressure", "sodium"]):
        hints.append("Focus on fat quality, saturated fat, and sodium.")
    if any(k in q for k in ["healthy", "alternative", "replace", "swap"]):
        hints.append("Suggest practical healthier swaps without changing cuisine drastically.")
    if not hints:
        hints.append("Answer generally with practical advice and avoid medical claims.")
    return "Intent hints:\n- " + "\n- ".join(hints)


# ----------------------------
# 3) Main function
# ----------------------------
def generate_explanation(
    food_label: str,
    nutrition: Optional[Dict],
    user_question: Optional[str] = None,
    model_name: str = "phi3:mini"
) -> str:
    """
    Dish-aware Q&A:
    - Uses a small local knowledge base for realism
    - Uses Ollama (offline) if installed; otherwise uses a safe fallback
    """

    if not user_question:
        user_question = (
            "Explain what this dish is, summarize nutrition, and suggest a healthier alternative. "
            "Also suggest a balanced meal pairing."
        )

    base = f"Food detected: {food_label}\n\n{_nutrition_text(nutrition)}\n\n{_dish_context(food_label)}\n\n{_intent_hints(user_question)}\n"

    if _ollama_available():
        prompt = (
            "You are a helpful nutrition assistant for Indian cuisine.\n"
            "Rules:\n"
            "1) Be realistic and dish-specific.\n"
            "2) Use the provided nutrition numbers when available.\n"
            "3) If information is missing, say so and give general advice.\n"
            "4) Avoid medical diagnosis; keep suggestions practical.\n"
            "5) Respond in a clean structure with short headings.\n\n"
            f"{base}\nUser question: {user_question}\n"
        )

        try:
            r = subprocess.run(
                ["ollama", "run", model_name],
                input=prompt,
                capture_output=True,
                text=True
            )
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
        except Exception:
            pass

    # Offline fallback (no Ollama)
    # Still realistic using nutrition + minimal rules
    tips = []
    if nutrition:
        if nutrition.get("calories_kcal", 0) > 300:
            tips.append("This is calorie-dense; keep portion small and add vegetables/salad.")
        if nutrition.get("fat_g", 0) > 15:
            tips.append("Fat is relatively high; reduce added oil/butter/cream where possible.")
        if nutrition.get("carbs_g", 0) > 45:
            tips.append("Carbs are high; balance with protein + fiber, and avoid extra bread/rice.")
    else:
        tips.append("Nutrition not available; add this dish to your nutrition CSV for precise values.")

    dish = DISH_KB.get(_norm(food_label))
    if dish:
        tips.append(f"Healthier alternative: {dish.get('healthier','')}")
        tips.append(f"Pairing: {dish.get('pairing','')}")

    return (
        f"{base}\n"
        "Suggestions:\n- " + "\n- ".join([t for t in tips if t.strip()])
    )
