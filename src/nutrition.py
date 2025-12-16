import pandas as pd
from pathlib import Path


def normalize_food_name(s: str) -> str:
    return (
        str(s).strip()
        .lower()
        .replace("-", "_")
        .replace(" ", "_")
    )

# Creates a CSV DB for storing Nutrional Facts.
class NutritionDB:
    """
    Expects columns:
      Food_Item, Calories_100g, Protein_g, Total_Fat_g, Cholesterol_mg,
      Sodium_mg, Total_Carbohydrates_g, Nutri_Score
    """
    def __init__(self, csv_path: str):
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Nutrition CSV not found: {self.csv_path}")

        df = pd.read_csv(self.csv_path)

        required = {
            "Food_Item",
            "Calories_100g",
            "Protein_g",
            "Total_Fat_g",
            "Cholesterol_mg",
            "Sodium_mg",
            "Total_Carbohydrates_g",
            "Nutri_Score",
        }
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Nutrition CSV missing columns: {missing}")

        df["food_norm"] = df["Food_Item"].apply(normalize_food_name)
        self.df = df

    def lookup(self, food_label: str):
        key = normalize_food_name(food_label)
        rows = self.df[self.df["food_norm"] == key]
        if rows.empty:
            return None

        r = rows.iloc[0]
        score = str(r["Nutri_Score"]).strip().upper()

        # keep only A–E if anything weird slips in
        if score not in {"A", "B", "C", "D", "E"}:
            score = "N/A"

        return {
            "food": str(r["Food_Item"]),
            "calories_100g": float(r["Calories_100g"]),
            "protein_g": float(r["Protein_g"]),
            "fat_g": float(r["Total_Fat_g"]),
            "carbs_g": float(r["Total_Carbohydrates_g"]),
            "cholesterol_mg": float(r["Cholesterol_mg"]),
            "sodium_mg": float(r["Sodium_mg"]),
            "nutri_score": score,
            "serving_size_g": 100.0,
        }
