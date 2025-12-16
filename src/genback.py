import json
import subprocess
from typing import Optional, Dict


def _ollama_available() -> bool:
    try:
        r = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
        return r.returncode == 0
    except Exception:
        return False


def generate_explanation(
    food_label: str,
    nutrition: Optional[Dict],
    user_question: Optional[str] = None,
    model_name: str = "phi3:mini"
) -> str:
    """
    If Ollama is installed, uses it locally.
    Otherwise returns a safe, simple explanation.

    Install Ollama (optional) and pull a model:
      brew install ollama
      ollama pull phi3:mini
    """
    base = f"Food detected: {food_label}.\n"
    if nutrition:
        base += (
            f"Nutrition (approx per {nutrition.get('serving_size_g',100)}g): "
            f"{nutrition['calories_kcal']} kcal, "
            f"protein {nutrition['protein_g']} g, "
            f"fat {nutrition['fat_g']} g, "
            f"carbs {nutrition['carbs_g']} g.\n"
        )
    else:
        base += "Nutrition: not found in the local nutrition table.\n"

    if not user_question:
        user_question = "Explain this food, summarize nutrition, and suggest a healthier alternative."

    if _ollama_available():
        prompt = (
            "You are a helpful nutrition assistant.\n"
            "Be concise, practical, and avoid medical claims.\n\n"
            f"{base}\nUser question: {user_question}\n"
        )
        payload = prompt
        try:
            r = subprocess.run(
                ["ollama", "run", model_name],
                input=payload,
                capture_output=True,
                text=True
            )
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip()
        except Exception:
            pass

    # Fallback (no GenAI installed)
    tips = []
    if nutrition:
        if nutrition["calories_kcal"] > 250:
            tips.append("This looks calorie-dense; consider a smaller portion or lighter sides.")
        if nutrition["fat_g"] > 15:
            tips.append("Fat is relatively high; consider grilling/air-frying or reducing added oil/butter.")
        tips.append("Add vegetables/salad for fiber and fullness.")
    else:
        tips.append("Add this dish to your nutrition.csv to enable calorie/macros display.")
    return base + "\nSuggestions:\n- " + "\n- ".join(tips)
