"""Nutrition database loader, exact dish matcher, and goal-aware meal recommender."""

from __future__ import annotations

import os
import re
from typing import Any

import pandas as pd

DEFAULT_DB_PATH = os.path.join("data", "Anuvaad_INDB_2024.11.xlsx")

# Exact mapping from the 20 Faster R-CNN dish categories to Anuvaad INDB food_name
CATEGORY_TO_DB_NAME: dict[str, str] = {
    "Chicken_Curry": "Chicken curry",
    "Plain_Omelette": "Plain omelette/omlet",
    "Spinach_Paneer": "Spinach paneer (Palak paneer)",
    "Appam": "Appam",
    "Avial": "Avial",
    "Banana_Chips": "Banana chips (Kele ke chips)",
    "Chapati_Roti": "Chapati/Roti",
    "Chocolate_Cake": "Chocolate cake",
    "Fruit_Salad": "Fruit salad (Phalon ka salaad)",
    "Idli": "Idli",
    "Kulfi": "Kulfi",
    "Marble_Cake": "Marble cake",
    "Masala_Dosa": "Masala dosa",
    "Masala_Vada": "Masala vada",
    "Mutton_Biryani": "Mutton biryani/biriyani",
    "Pancake": "Pancake",
    "Sambar": "Sambar",
    "Uttapam": "Uttapam",
    "Lemonade": "Lemonade",
    "Rice_Puttu": "Rice puttu (Ari puttu)",
}

# Key ingredients per dish (per 100g culinary composition)
DISH_INGREDIENTS: dict[str, list[str]] = {
    "Chicken curry": ["Chicken", "Onion & Tomato", "Ginger-Garlic", "Spices", "Cooking Oil"],
    "Plain omelette/omlet": ["Whole Eggs", "Onion & Chilli", "Salt & Pepper", "Oil / Butter"],
    "Spinach paneer (Palak paneer)": ["Spinach (Palak)", "Paneer", "Onion-Tomato", "Garlic & Spices", "Cream / Oil"],
    "Appam": ["Fermented Rice Batter", "Coconut Milk", "Yeast / Toddy", "Sugar & Salt"],
    "Avial": ["Mixed Vegetables", "Grated Coconut", "Curd (Yogurt)", "Curry Leaves", "Coconut Oil"],
    "Banana chips (Kele ke chips)": ["Raw Banana", "Coconut / Cooking Oil", "Turmeric & Salt"],
    "Chapati/Roti": ["Whole Wheat Flour (Atta)", "Water", "Pinch of Salt / Ghee"],
    "Chocolate cake": ["Refined Flour", "Sugar", "Cocoa", "Butter / Oil", "Eggs / Milk"],
    "Fruit salad (Phalon ka salaad)": ["Seasonal Fresh Fruits", "Chaat Masala / Lemon", "Light Dressing"],
    "Idli": ["Fermented Rice", "Urad Dal (Black Gram)", "Fenugreek Seeds", "Salt"],
    "Kulfi": ["Reduced Whole Milk", "Sugar", "Cardamom", "Pistachio / Almonds"],
    "Marble cake": ["Refined Flour", "Sugar", "Butter", "Eggs / Milk", "Cocoa Swirl"],
    "Masala dosa": ["Fermented Rice-Dal Crepe", "Spiced Potato Filling", "Onion & Mustard", "Oil / Ghee"],
    "Masala vada": ["Chana Dal (Bengal Gram)", "Onion & Green Chilli", "Curry Leaves & Fennel", "Frying Oil"],
    "Mutton biryani/biriyani": ["Basmati Rice", "Mutton", "Yogurt & Fried Onion", "Whole Spices", "Ghee / Oil"],
    "Pancake": ["Flour", "Milk", "Egg", "Sugar", "Butter"],
    "Sambar": ["Toor Dal (Pigeon Pea)", "Mixed Vegetables", "Tamarind", "Sambar Spices", "Tempering Oil"],
    "Uttapam": ["Fermented Rice-Dal Batter", "Onion & Tomato", "Green Chilli", "Oil"],
    "Lemonade": ["Lemon Juice", "Water", "Sugar", "Pinch of Salt"],
    "Rice puttu (Ari puttu)": ["Steamed Rice Flour", "Grated Coconut", "Water & Salt"],
    "Banana (Ripe)": ["Natural Fruit Sugars", "Dietary Fiber", "Potassium & Vitamin B6"],
    "Apple (Fresh)": ["Fresh Apple Pulp & Skin", "Soluble Fiber (Pectin)", "Natural Fructose"],
    "Plain Curd / Yogurt (Dahi)": ["Cultured Milk", "Live Probiotics", "Calcium & Protein"],
    "Whole Milk": ["Milk Protein (Casein & Whey)", "Lactose", "Milk Fat & Calcium"],
    "Grilled Chicken Breast": ["Lean Chicken Breast", "Minimal Seasoning"],
    "Paneer (Cottage Cheese)": ["Coagulated Milk Curd", "Milk Protein & Fat", "Calcium"],
    "Whole Wheat Bread": ["Whole Wheat Flour", "Yeast", "Water & Salt"],
    "White Bread": ["Refined Wheat Flour", "Yeast", "Sugar & Salt"],
}

# Everyday staple whole foods (per 100g) absent from Anuvaad's cooked-recipe sheet
WHOLE_FOOD_STAPLES: list[dict[str, Any]] = [
    {"food_code": "STAPLE01", "food_name": "Banana (Ripe)", "primarysource": "staple_db", "energy_kcal": 89.0, "protein_g": 1.1, "carb_g": 22.8, "fat_g": 0.3, "fibre_g": 2.6, "freesugar_g": 12.2, "sodium_mg": 1.0, "sfa_mg": 110.0, "cholesterol_mg": 0.0, "servings_unit": "banana", "unit_serving_energy_kcal": 105.0, "unit_serving_protein_g": 1.3, "unit_serving_carb_g": 27.0, "unit_serving_fat_g": 0.4, "unit_serving_fibre_g": 3.1},
    {"food_code": "STAPLE02", "food_name": "Apple (Fresh)", "primarysource": "staple_db", "energy_kcal": 52.0, "protein_g": 0.3, "carb_g": 13.8, "fat_g": 0.2, "fibre_g": 2.4, "freesugar_g": 10.4, "sodium_mg": 1.0, "sfa_mg": 30.0, "cholesterol_mg": 0.0, "servings_unit": "apple", "unit_serving_energy_kcal": 95.0, "unit_serving_protein_g": 0.5, "unit_serving_carb_g": 25.0, "unit_serving_fat_g": 0.3, "unit_serving_fibre_g": 4.4},
    {"food_code": "STAPLE03", "food_name": "Orange (Fresh)", "primarysource": "staple_db", "energy_kcal": 47.0, "protein_g": 0.9, "carb_g": 11.8, "fat_g": 0.1, "fibre_g": 2.4, "freesugar_g": 9.4, "sodium_mg": 0.0, "sfa_mg": 15.0, "cholesterol_mg": 0.0, "servings_unit": "orange", "unit_serving_energy_kcal": 62.0, "unit_serving_protein_g": 1.2, "unit_serving_carb_g": 15.4, "unit_serving_fat_g": 0.2, "unit_serving_fibre_g": 3.1},
    {"food_code": "STAPLE04", "food_name": "Mango (Ripe)", "primarysource": "staple_db", "energy_kcal": 60.0, "protein_g": 0.8, "carb_g": 15.0, "fat_g": 0.4, "fibre_g": 1.6, "freesugar_g": 13.7, "sodium_mg": 1.0, "sfa_mg": 90.0, "cholesterol_mg": 0.0, "servings_unit": "bowl", "unit_serving_energy_kcal": 99.0, "unit_serving_protein_g": 1.4, "unit_serving_carb_g": 24.7, "unit_serving_fat_g": 0.6, "unit_serving_fibre_g": 2.6},
    {"food_code": "STAPLE05", "food_name": "Plain Curd / Yogurt (Dahi)", "primarysource": "staple_db", "energy_kcal": 61.0, "protein_g": 3.5, "carb_g": 4.7, "fat_g": 3.3, "fibre_g": 0.0, "freesugar_g": 4.7, "sodium_mg": 46.0, "sfa_mg": 2100.0, "cholesterol_mg": 13.0, "servings_unit": "bowl", "unit_serving_energy_kcal": 92.0, "unit_serving_protein_g": 5.2, "unit_serving_carb_g": 7.0, "unit_serving_fat_g": 4.9, "unit_serving_fibre_g": 0.0},
    {"food_code": "STAPLE06", "food_name": "Whole Milk", "primarysource": "staple_db", "energy_kcal": 61.0, "protein_g": 3.2, "carb_g": 4.8, "fat_g": 3.3, "fibre_g": 0.0, "freesugar_g": 5.0, "sodium_mg": 43.0, "sfa_mg": 1900.0, "cholesterol_mg": 10.0, "servings_unit": "glass", "unit_serving_energy_kcal": 150.0, "unit_serving_protein_g": 7.9, "unit_serving_carb_g": 11.7, "unit_serving_fat_g": 8.0, "unit_serving_fibre_g": 0.0},
    {"food_code": "STAPLE07", "food_name": "Paneer (Cottage Cheese)", "primarysource": "staple_db", "energy_kcal": 265.0, "protein_g": 18.3, "carb_g": 1.2, "fat_g": 20.8, "fibre_g": 0.0, "freesugar_g": 1.2, "sodium_mg": 18.0, "sfa_mg": 13000.0, "cholesterol_mg": 55.0, "servings_unit": "serving (100g)", "unit_serving_energy_kcal": 265.0, "unit_serving_protein_g": 18.3, "unit_serving_carb_g": 1.2, "unit_serving_fat_g": 20.8, "unit_serving_fibre_g": 0.0},
    {"food_code": "STAPLE08", "food_name": "Grilled Chicken Breast", "primarysource": "staple_db", "energy_kcal": 165.0, "protein_g": 31.0, "carb_g": 0.0, "fat_g": 3.6, "fibre_g": 0.0, "freesugar_g": 0.0, "sodium_mg": 74.0, "sfa_mg": 1000.0, "cholesterol_mg": 85.0, "servings_unit": "piece (100g)", "unit_serving_energy_kcal": 165.0, "unit_serving_protein_g": 31.0, "unit_serving_carb_g": 0.0, "unit_serving_fat_g": 3.6, "unit_serving_fibre_g": 0.0},
    {"food_code": "STAPLE09", "food_name": "Whole Wheat Bread", "primarysource": "staple_db", "energy_kcal": 247.0, "protein_g": 13.0, "carb_g": 41.0, "fat_g": 3.4, "fibre_g": 6.8, "freesugar_g": 4.3, "sodium_mg": 400.0, "sfa_mg": 700.0, "cholesterol_mg": 0.0, "servings_unit": "slice", "unit_serving_energy_kcal": 69.0, "unit_serving_protein_g": 3.6, "unit_serving_carb_g": 11.5, "unit_serving_fat_g": 1.0, "unit_serving_fibre_g": 1.9},
    {"food_code": "STAPLE10", "food_name": "White Bread", "primarysource": "staple_db", "energy_kcal": 266.0, "protein_g": 8.9, "carb_g": 49.0, "fat_g": 3.3, "fibre_g": 2.7, "freesugar_g": 5.0, "sodium_mg": 490.0, "sfa_mg": 700.0, "cholesterol_mg": 0.0, "servings_unit": "slice", "unit_serving_energy_kcal": 67.0, "unit_serving_protein_g": 2.2, "unit_serving_carb_g": 12.3, "unit_serving_fat_g": 0.8, "unit_serving_fibre_g": 0.7},
]

# Descriptive visual prompts for key dishes to maximize CLIP accuracy
CLIP_VISUAL_PROMPTS: dict[str, str] = {
    "Chicken curry": "bowl of spiced Indian chicken curry with chicken pieces in gravy",
    "Plain omelette/omlet": "plain cooked yellow fried egg omelette folded on a plate",
    "Spinach paneer (Palak paneer)": "green palak paneer spinach curry gravy with white paneer cubes",
    "Appam": "bowl-shaped white South Indian appam lacy rice pancake",
    "Avial": "Kerala avial mixed vegetables in white coconut yogurt gravy",
    "Banana chips (Kele ke chips)": "crispy yellow round fried banana chips",
    "Chapati/Roti": "round brown whole wheat Indian chapati roti flatbread on a plate",
    "Chocolate cake": "slice of dark chocolate layer cake with frosting",
    "Fruit salad (Phalon ka salaad)": "bowl of fresh chopped colorful mixed fruit salad",
    "Idli": "white steamed round South Indian idli rice cakes on a plate",
    "Kulfi": "creamy Indian kulfi frozen milk ice cream popsicle or cone",
    "Marble cake": "sliced marble cake with swirled chocolate and vanilla sponge",
    "Masala dosa": "crispy golden rolled or folded South Indian masala dosa crepe",
    "Masala vada": "crispy deep fried brown round South Indian masala vada lentil fritters",
    "Mutton biryani/biriyani": "plate of spiced Indian mutton biryani basmati rice with meat",
    "Pancake": "stack of thick golden breakfast pancakes",
    "Sambar": "bowl of orange yellow South Indian sambar lentil vegetable stew",
    "Uttapam": "thick round South Indian uttapam savory pancake topped with onions and tomatoes",
    "Lemonade": "tall clear glass of fresh yellow lemon juice lemonade",
    "Rice puttu (Ari puttu)": "cylindrical white steamed Kerala rice puttu layered with grated coconut",
    "Boiled egg (Ubla anda)": "peeled or halved white boiled chicken egg",
    "Boiled rice (Uble chawal)": "bowl or plate of steamed plain white basmati boiled rice",
    "Poha": "yellow Indian flattened rice poha breakfast with peanuts and curry leaves",
    "Potato samosa (Aloo ka samosa)": "crispy golden triangular fried Indian samosa pastry",
    "Plain parantha/paratha": "flaky golden pan-fried Indian paratha flatbread",
    "Potato parantha/paratha (Aloo ka parantha/paratha)": "stuffed golden Indian aloo paratha flatbread",
    "Paneer (Cottage Cheese)": "cubes of fresh white paneer cottage cheese",
    "Plain Curd / Yogurt (Dahi)": "bowl of smooth white plain curd dahi yogurt",
    "Dal tadka": "bowl of yellow Indian dal tadka lentils tempered with spices",
}

CLIP_EXCLUDE_PATTERN = re.compile(
    r"\b(?:stock|premix|amylase|masala blend|panch phoran|icing|seasoning|essence|"
    r"concentrate|extract|flour|powder|raw\s+rice|pickle|pickled|achaar|aspic|jellied|biscuit)\b",
    re.IGNORECASE,
)

NUTRITION_FIELDS = [
    ("energy_kcal", "unit_serving_energy_kcal"),
    ("protein_g", "unit_serving_protein_g"),
    ("carb_g", "unit_serving_carb_g"),
    ("fat_g", "unit_serving_fat_g"),
    ("fibre_g", "unit_serving_fibre_g"),
    ("freesugar_g", "unit_serving_freesugar_g"),
    ("sodium_mg", "unit_serving_sodium_mg"),
    ("sfa_mg", "unit_serving_sfa_mg"),
    ("cholesterol_mg", "unit_serving_cholesterol_mg"),
]

# Keywords used to exclude raw spices, plain beverages, stocks, and condiments from meal recommendations
NON_MEAL_PATTERN = re.compile(
    r"\b(?:tea|chai|coffee|espresso|water|pani|canjee|stock|pickle|pickled|achaar|chutney|powder|"
    r"premix|masala blend|panch phoran|squash|punch|jam|sauce|syrup|seasoning|spice|aspic|jellied)\b",
    re.IGNORECASE,
)

MEAT_PATTERN = re.compile(
    r"\b(?:chicken|mutton|fish|prawn|shrimp|meat|lamb|goat|beef|pork|keema|kheema|sausage|bacon|ham|turkey|crab|consomme|broth|roghan\s+josh|rogan\s+josh|nihari|haleem)\b",
    re.IGNORECASE,
)
EGG_PATTERN = re.compile(r"\b(?:egg|omelette|omlet|anda|ande|bhurji|frittata)\b", re.IGNORECASE)
DAIRY_PATTERN = re.compile(
    r"\b(?:paneer|cheese|milk|doodh|curd|dahi|yogurt|yoghurt|lassi|chaas|butter|ghee|cream|kulfi|khoya|mawa|malai|kheer|rabri|payasam|shrikhand|custard|ice\s*cream)\b",
    re.IGNORECASE,
)


def load_food_database(db_path: str = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load and sanitize the Anuvaad INDB Excel database."""
    if not os.path.exists(db_path):
        return pd.DataFrame()

    df = pd.read_excel(db_path)
    staples_df = pd.DataFrame(WHOLE_FOOD_STAPLES)
    df = pd.concat([df, staples_df], ignore_index=True)
    for col_100g, col_srv in NUTRITION_FIELDS:
        if col_100g in df.columns:
            df[col_100g] = pd.to_numeric(df[col_100g], errors="coerce").fillna(0.0)
        else:
            df[col_100g] = 0.0
        if col_srv in df.columns:
            df[col_srv] = pd.to_numeric(df[col_srv], errors="coerce")
        else:
            df[col_srv] = float("nan")

    if "servings_unit" in df.columns:
        df["servings_unit"] = df["servings_unit"].fillna("").astype(str).str.strip()
    else:
        df["servings_unit"] = ""

    return df


def find_food_row(df: pd.DataFrame, query: str) -> pd.Series | None:
    """Resolve a vision category or free-text food name to the best Anuvaad DB row."""
    if df.empty or not query:
        return None

    clean_q = query.strip()

    # 1. Exact mapped category name
    if clean_q in CATEGORY_TO_DB_NAME:
        target_name = CATEGORY_TO_DB_NAME[clean_q]
        exact = df[df["food_name"].str.lower() == target_name.lower()]
        if not exact.empty:
            return exact.iloc[0]

    # 2. Exact case-insensitive match on food_name
    normalized = clean_q.replace("_", " ")
    exact = df[df["food_name"].str.lower() == normalized.lower()]
    if not exact.empty:
        return exact.iloc[0]

    # 3. Substring match on normalized query (prefer shortest food_name)
    escaped = re.escape(normalized)
    matches = df[df["food_name"].str.contains(escaped, case=False, na=False)]
    if not matches.empty:
        return matches.assign(_len=matches["food_name"].str.len()).sort_values("_len").iloc[0]

    # 4. Token-based overlap match (handles "Chapati Roti" vs "Chapati/Roti" or "Palak Paneer")
    tokens = [t for t in re.split(r"[\s_/,-]+", normalized) if len(t) >= 3]
    if tokens:
        scores = df["food_name"].apply(
            lambda name: sum(1 for tok in tokens if tok.lower() in str(name).lower())
        )
        best_score = int(scores.max())
        if best_score > 0:
            best_matches = df[scores == best_score]
            return best_matches.assign(_len=best_matches["food_name"].str.len()).sort_values("_len").iloc[0]

    return None


def search_foods(df: pd.DataFrame, query: str, limit: int = 15) -> pd.DataFrame:
    """Search Anuvaad DB by substring or token match."""
    if df.empty:
        return df
    q = query.strip()
    if not q:
        return df.head(limit)

    tokens = [t for t in re.split(r"[\s_/,-]+", q) if t]
    mask = pd.Series(True, index=df.index)
    for tok in tokens:
        mask &= df["food_name"].str.contains(re.escape(tok), case=False, na=False)
    hits = df[mask]
    if hits.empty:
        # Fallback: match any token
        any_mask = pd.Series(False, index=df.index)
        for tok in tokens:
            any_mask |= df["food_name"].str.contains(re.escape(tok), case=False, na=False)
        hits = df[any_mask]
    return hits.assign(_len=hits["food_name"].str.len()).sort_values("_len").drop(columns=["_len"]).head(limit)


def has_valid_serving(row: pd.Series) -> bool:
    """Return True if the row has valid per-serving nutrition and unit name."""
    unit = str(row.get("servings_unit", "") or "").strip()
    srv_kcal = row.get("unit_serving_energy_kcal")
    return bool(unit) and pd.notna(srv_kcal) and float(srv_kcal) > 0


def estimate_serving_grams(row: pd.Series) -> float:
    """Estimate grams per single serving from unit_serving_energy_kcal / (energy_kcal / 100)."""
    kcal_100 = float(row.get("energy_kcal", 0.0) or 0.0)
    srv_kcal = row.get("unit_serving_energy_kcal")
    if kcal_100 > 0 and pd.notna(srv_kcal) and float(srv_kcal) > 0:
        return round(float(srv_kcal) / kcal_100 * 100.0, 1)
    return 100.0


def compute_item_nutrition(
    row: pd.Series,
    mode: str = "serving",
    quantity: float = 1.0,
    grams: float = 100.0,
) -> dict[str, Any]:
    """Compute exact nutrition for a dish given serving count or grams."""
    use_serving = mode == "serving" and has_valid_serving(row)
    result: dict[str, Any] = {
        "food_name": str(row["food_name"]),
        "mode": "serving" if use_serving else "grams",
        "servings_unit": str(row.get("servings_unit", "") or "100g"),
        "quantity": float(quantity) if use_serving else 1.0,
        "grams": float(round(estimate_serving_grams(row) * quantity, 1)) if use_serving else float(grams),
    }

    for col_100g, col_srv in NUTRITION_FIELDS:
        if use_serving and pd.notna(row.get(col_srv)):
            val = float(row[col_srv]) * float(quantity)
        else:
            val = float(row.get(col_100g, 0.0) or 0.0) * (float(grams) / 100.0)
        result[col_100g] = round(max(0.0, val), 2)

    # Flag Anuvaad recipe-level oil absorption anomalies (e.g., deep-fried recipes counting entire pan oil)
    fat_100 = float(row.get("fat_g", 0.0) or 0.0)
    srv_kcal = row.get("unit_serving_energy_kcal")
    result["has_frying_oil_anomaly"] = bool(
        fat_100 > 55.0 or (pd.notna(srv_kcal) and float(srv_kcal) > 1000.0)
    )
    return result


def get_dish_ingredients(food_name: str) -> list[str]:
    """Return key culinary ingredients for a food item."""
    if food_name in DISH_INGREDIENTS:
        return DISH_INGREDIENTS[food_name]

    # Heuristic ingredient extraction for any other Anuvaad dish
    lower = food_name.lower()
    ingredients: list[str] = []
    keyword_map = [
        ("paneer", "Paneer"),
        ("chicken", "Chicken"),
        ("mutton", "Mutton"),
        ("fish", "Fish"),
        ("egg", "Eggs"),
        ("dal", "Lentils (Dal)"),
        ("rice", "Rice"),
        ("pulao", "Basmati Rice & Spices"),
        ("biryani", "Rice & Spices"),
        ("roti", "Whole Wheat Flour"),
        ("chapati", "Whole Wheat Flour"),
        ("parantha", "Wheat Flour & Ghee/Oil"),
        ("spinach", "Spinach"),
        ("palak", "Spinach"),
        ("potato", "Potato"),
        ("aloo", "Potato"),
        ("pea", "Green Peas"),
        ("matar", "Green Peas"),
        ("curd", "Curd / Yogurt"),
        ("raita", "Curd & Spices"),
        ("coconut", "Coconut"),
        ("tomato", "Tomato"),
        ("broccoli", "Broccoli"),
        ("cabbage", "Cabbage"),
        ("cheese", "Cheese"),
    ]
    for kw, label in keyword_map:
        if kw in lower and label not in ingredients:
            ingredients.append(label)
    if not ingredients:
        ingredients.append(food_name.split("(")[0].strip())
    ingredients.append("Indian Spices & Oil")
    return ingredients[:5]


def get_per_100g_profile(row: pd.Series) -> dict[str, Any]:
    """Return exact per-100g nutrition plus macro calorie percentages and ingredients."""
    kcal = float(row.get("energy_kcal", 0.0) or 0.0)
    prot = float(row.get("protein_g", 0.0) or 0.0)
    carb = float(row.get("carb_g", 0.0) or 0.0)
    fat = float(row.get("fat_g", 0.0) or 0.0)
    fibre = float(row.get("fibre_g", 0.0) or 0.0)
    sugar = float(row.get("freesugar_g", 0.0) or 0.0)
    sodium = float(row.get("sodium_mg", 0.0) or 0.0)
    sfa = float(row.get("sfa_mg", 0.0) or 0.0)

    macro_cals = max(1e-6, prot * 4.0 + carb * 4.0 + fat * 9.0)
    return {
        "food_name": str(row["food_name"]),
        "ingredients": get_dish_ingredients(str(row["food_name"])),
        "energy_kcal": round(kcal, 1),
        "protein_g": round(prot, 1),
        "carb_g": round(carb, 1),
        "fat_g": round(fat, 1),
        "fibre_g": round(fibre, 1),
        "freesugar_g": round(sugar, 1),
        "sodium_mg": round(sodium, 0),
        "sfa_mg": round(sfa, 0),
        "protein_pct": round((prot * 4.0 / macro_cals) * 100.0),
        "carb_pct": round((carb * 4.0 / macro_cals) * 100.0),
        "fat_pct": round((fat * 9.0 / macro_cals) * 100.0),
        "has_frying_oil_anomaly": bool(fat > 55.0),
    }


def matches_diet_preference(food_name: str, dietary_pref: str) -> bool:
    """Filter food names by dietary preference."""
    if dietary_pref == "Any":
        return True
    if dietary_pref == "Eggetarian":
        return not bool(MEAT_PATTERN.search(food_name))
    if dietary_pref == "Vegetarian":
        return not bool(MEAT_PATTERN.search(food_name)) and not bool(EGG_PATTERN.search(food_name))
    if dietary_pref == "Vegan":
        return (
            not bool(MEAT_PATTERN.search(food_name))
            and not bool(EGG_PATTERN.search(food_name))
            and not bool(DAIRY_PATTERN.search(food_name))
        )
    return True


def recommend_foods(
    df: pd.DataFrame,
    goal: str,
    dietary_pref: str = "Any",
    avoid_keywords: str = "",
    remaining_kcal: float | None = None,
    remaining_protein_g: float | None = None,
    top_n: int = 6,
) -> pd.DataFrame:
    """Recommend realistic Indian meals/dishes tailored to goal, diet preference, and remaining macros."""
    if df.empty:
        return df

    candidates = df.copy()
    # Keep actual dishes with valid serving data and realistic recipe fat levels (< 45g fat / 100g)
    candidates = candidates[
        candidates["servings_unit"].str.len() > 0
    ]
    candidates = candidates[candidates["unit_serving_energy_kcal"].notna()]
    candidates = candidates[
        (candidates["unit_serving_energy_kcal"] >= 45.0)
        & (candidates["unit_serving_energy_kcal"] <= 750.0)
        & (candidates["fat_g"] <= 40.0)
    ]
    # Filter out rows with inconsistent Atwater macro sums (e.g., Anuvaad soup stock artifacts)
    atwater_kcal = (
        4.0 * candidates["unit_serving_protein_g"].fillna(0.0)
        + 4.0 * candidates["unit_serving_carb_g"].fillna(0.0)
        + 9.0 * candidates["unit_serving_fat_g"].fillna(0.0)
    )
    candidates = candidates[
        (atwater_kcal - candidates["unit_serving_energy_kcal"]).abs()
        <= (candidates["unit_serving_energy_kcal"] * 0.35)
    ]
    candidates = candidates[~candidates["food_name"].str.contains(NON_MEAL_PATTERN, na=False)]

    # Dietary preference filter
    candidates = candidates[
        candidates["food_name"].apply(lambda n: matches_diet_preference(str(n), dietary_pref))
    ]

    # Allergy / avoid keywords filter
    avoid_list = [k.strip() for k in avoid_keywords.split(",") if k.strip()]
    for kw in avoid_list:
        candidates = candidates[~candidates["food_name"].str.contains(re.escape(kw), case=False, na=False)]

    if candidates.empty:
        return candidates

    kcal = candidates["unit_serving_energy_kcal"].clip(lower=1.0)
    prot = candidates["unit_serving_protein_g"].fillna(0.0)
    carb = candidates["unit_serving_carb_g"].fillna(0.0)
    fat = candidates["unit_serving_fat_g"].fillna(0.0)
    fibre = candidates["unit_serving_fibre_g"].fillna(0.0)
    sugar = candidates["unit_serving_freesugar_g"].fillna(0.0)
    sodium = candidates["unit_serving_sodium_mg"].fillna(0.0)
    sfa = candidates["unit_serving_sfa_mg"].fillna(0.0)

    if goal == "Muscle Gain":
        # Prioritize protein per serving and protein-to-calorie density
        score = prot * 3.0 + (prot / kcal) * 400.0 + fibre * 0.5 - sugar * 0.5
        if remaining_protein_g is not None and remaining_protein_g > 15:
            score = score + (prot >= 10.0).astype(float) * 8.0
    elif goal == "Weight Loss":
        # High satiety (protein + fiber) per calorie, moderate calories per serving
        score = ((prot * 2.5 + fibre * 2.0) / kcal) * 350.0 - (kcal / 120.0) - sugar * 0.6
    elif goal == "Diabetes Management":
        # Low free sugar, high fiber-to-carb ratio, moderate/controlled carbs per serving
        excess_carb = (carb - 40.0).clip(lower=0.0)
        score = fibre * 3.5 + prot * 0.9 - sugar * 3.0 - (carb / 6.0) - (excess_carb / 2.5) - (kcal / 150.0)
    elif goal == "Heart Health":
        # Low saturated fat, low sodium, high fiber & protein, moderate calories
        score = fibre * 3.0 + prot * 0.8 - (sfa / 1200.0) - (sodium / 220.0) - (fat / 5.0) - sugar * 0.8 - (kcal / 180.0)
    else:  # Balanced Maintenance
        score = prot * 2.0 + fibre * 2.0 - sugar * 1.0 - (fat / 12.0)

    if remaining_kcal is not None and remaining_kcal > 0:
        # Gently penalize dishes that blow past remaining daily calorie budget
        over_budget = (kcal - remaining_kcal).clip(lower=0.0)
        score = score - (over_budget / 60.0)

    candidates = candidates.assign(_score=score).sort_values("_score", ascending=False)
    cols = [
        "food_name",
        "servings_unit",
        "energy_kcal",
        "protein_g",
        "carb_g",
        "fat_g",
        "fibre_g",
        "unit_serving_energy_kcal",
        "unit_serving_protein_g",
        "unit_serving_carb_g",
        "unit_serving_fat_g",
        "unit_serving_fibre_g",
    ]
    return candidates[cols].head(top_n).reset_index(drop=True)


def get_clip_food_pool(df: pd.DataFrame) -> list[tuple[str, str]]:
    """Return (food_name, clip_prompt) pairs for clean zero-shot food classification."""
    if df.empty:
        return []
    pool = df[~df["food_name"].str.contains(CLIP_EXCLUDE_PATTERN, na=False)]
    items: list[tuple[str, str]] = []
    for raw_name in pool["food_name"].tolist():
        name = str(raw_name).strip()
        if not name:
            continue
        if name in CLIP_VISUAL_PROMPTS:
            prompt = f"a food photograph of {CLIP_VISUAL_PROMPTS[name]}"
        else:
            clean = re.sub(r"\([^)]*\)", "", name).replace("/", " or ").strip(" ,")
            prompt = f"a food photograph of {clean or name}"
        items.append((name, prompt))
    return items
