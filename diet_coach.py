"""Personal Diet Coach: daily target calculation, meal evaluation, AI & rule-based coaching."""

from __future__ import annotations

from typing import Any

import pandas as pd

ACTIVITY_MULTIPLIERS = {
    "Sedentary (desk job, little exercise)": 1.2,
    "Lightly Active (1-3 days/week)": 1.375,
    "Moderately Active (3-5 days/week)": 1.55,
    "Very Active (6-7 days/week)": 1.725,
    "Athlete / Physical Job": 1.9,
}

MEAL_SHARE = {
    "Breakfast": 0.25,
    "Lunch": 0.35,
    "Dinner": 0.30,
    "Snack": 0.12,
}


def compute_daily_targets(
    age: int,
    gender: str,
    weight_kg: float,
    height_cm: float,
    activity_label: str,
    goal: str,
) -> dict[str, float]:
    """Compute BMR, TDEE, and goal-tailored daily macro targets."""
    # Mifflin-St Jeor equation
    bmr = 10.0 * weight_kg + 6.25 * height_cm - 5.0 * age + (5.0 if gender == "Male" else -161.0)
    tdee = bmr * ACTIVITY_MULTIPLIERS.get(activity_label, 1.375)

    if goal == "Weight Loss":
        calories = max(1200.0, tdee - 450.0)
        protein_g = max(weight_kg * 1.4, (calories * 0.28) / 4.0)
        fat_g = (calories * 0.25) / 9.0
        fiber_g = 30.0
    elif goal == "Muscle Gain":
        calories = tdee + 300.0
        protein_g = max(weight_kg * 1.8, (calories * 0.30) / 4.0)
        fat_g = (calories * 0.25) / 9.0
        fiber_g = 32.0
    elif goal == "Diabetes Management":
        calories = max(1300.0, tdee - 150.0)
        protein_g = max(weight_kg * 1.3, (calories * 0.25) / 4.0)
        fat_g = (calories * 0.30) / 9.0
        fiber_g = 35.0
    elif goal == "Heart Health":
        calories = max(1300.0, tdee - 150.0)
        protein_g = max(weight_kg * 1.2, (calories * 0.22) / 4.0)
        fat_g = (calories * 0.25) / 9.0
        fiber_g = 35.0
    else:  # Balanced Maintenance
        calories = tdee
        protein_g = max(weight_kg * 1.2, (calories * 0.22) / 4.0)
        fat_g = (calories * 0.28) / 9.0
        fiber_g = 28.0

    carb_calories = max(200.0, calories - (protein_g * 4.0 + fat_g * 9.0))
    carb_g = carb_calories / 4.0

    return {
        "bmr": round(bmr),
        "tdee": round(tdee),
        "calories": round(calories),
        "protein_g": round(protein_g),
        "carb_g": round(carb_g),
        "fat_g": round(fat_g),
        "fibre_g": round(fiber_g),
    }


def evaluate_meal_against_targets(
    meal_totals: dict[str, float],
    targets: dict[str, float],
    goal: str,
    meal_type: str = "Lunch",
    logged_today: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Score the meal (0-100) and generate structured macro & health diagnostics."""
    share = MEAL_SHARE.get(meal_type, 0.30)
    meal_kcal_budget = max(150.0, targets["calories"] * share)
    meal_prot_target = max(10.0, targets["protein_g"] * share)
    meal_carb_budget = max(20.0, targets["carb_g"] * share)
    meal_fat_budget = max(8.0, targets["fat_g"] * share)
    meal_fibre_target = max(4.0, targets["fibre_g"] * share)

    kcal = meal_totals.get("energy_kcal", 0.0)
    prot = meal_totals.get("protein_g", 0.0)
    carb = meal_totals.get("carb_g", 0.0)
    fat = meal_totals.get("fat_g", 0.0)
    fibre = meal_totals.get("fibre_g", 0.0)
    sugar = meal_totals.get("freesugar_g", 0.0)
    sodium = meal_totals.get("sodium_mg", 0.0)
    sfa_g = meal_totals.get("sfa_mg", 0.0) / 1000.0

    score = 80
    strengths: list[str] = []
    watchouts: list[str] = []
    actions: list[str] = []

    # Protein check
    prot_ratio = prot / meal_prot_target if meal_prot_target > 0 else 1.0
    if prot_ratio >= 0.9:
        score += 10
        strengths.append(f"Strong protein hit ({prot:.1f}g vs ~{meal_prot_target:.0f}g {meal_type.lower()} target).")
    elif prot_ratio < 0.55:
        score -= 15 if goal in ("Muscle Gain", "Weight Loss") else 8
        gap = max(5.0, meal_prot_target - prot)
        watchouts.append(f"Low protein ({prot:.1f}g; short by ~{gap:.0f}g for your {meal_type.lower()} target).")
        actions.append(f"Add ~{gap:.0f}g protein (e.g., 1 bowl curd/dal, 75g paneer/tofu, or 2 boiled eggs).")

    # Calorie check
    if kcal > meal_kcal_budget * 1.35:
        over = kcal - meal_kcal_budget
        score -= 18 if goal == "Weight Loss" else 10
        watchouts.append(f"Calorie-dense meal ({kcal:.0f} kcal, ~{over:.0f} kcal above a typical {meal_type.lower()} budget of {meal_kcal_budget:.0f} kcal).")
        actions.append("Scale back portion size by ~25% or swap fried sides for a high-fiber salad/buttermilk.")
    elif kcal <= meal_kcal_budget * 1.1 and kcal >= meal_kcal_budget * 0.45:
        score += 5
        strengths.append(f"Calories ({kcal:.0f} kcal) fit well within your {meal_type.lower()} budget (~{meal_kcal_budget:.0f} kcal).")

    # Goal-specific checks
    if goal == "Diabetes Management":
        if sugar > 8.0 or carb > meal_carb_budget * 1.25:
            score -= 18
            watchouts.append(f"High glycemic load ({carb:.1f}g carbs, {sugar:.1f}g free sugar) may spike blood glucose.")
            actions.append("Pair carbs with fiber & protein first (e.g., cucumber/sprouts salad + dal/paneer) and halve sweet/refined portions.")
        if fibre >= meal_fibre_target:
            score += 8
            strengths.append(f"Good dietary fiber ({fibre:.1f}g) helps blunt post-meal glucose spikes.")
        else:
            actions.append(f"Boost fiber by {max(2.0, meal_fibre_target - fibre):.0f}g with sautéed greens or raw salad.")

    if goal == "Heart Health":
        if sodium > 800.0:
            score -= 12
            watchouts.append(f"Elevated sodium ({sodium:.0f} mg) for one meal (aim < 700 mg/meal).")
            actions.append("Skip extra pickles/papad/table salt and hydrate with potassium-rich veggies or fruit.")
        if sfa_g > 8.0 or fat > meal_fat_budget * 1.35:
            score -= 14
            watchouts.append(f"High fat/saturated fat ({fat:.1f}g fat, ~{sfa_g:.1f}g sat fat).")
            actions.append("Reduce ghee/cream/deep-fried items and opt for steamed, grilled, or lightly sautéed preparations.")

    if goal == "Weight Loss" and fibre < meal_fibre_target * 0.6:
        watchouts.append(f"Low fiber ({fibre:.1f}g) may leave you hungry sooner.")
        actions.append("Add a low-calorie vegetable sabzi or bowl of cucumber/tomato kachumber for volume & satiety.")

    if not strengths:
        strengths.append(f"Provides {kcal:.0f} kcal of energy and {carb:.1f}g carbs to fuel your day.")

    # Remaining daily budget context
    already = logged_today or {"energy_kcal": 0.0, "protein_g": 0.0, "carb_g": 0.0, "fat_g": 0.0}
    rem_kcal = targets["calories"] - (already["energy_kcal"] + kcal)
    rem_prot = targets["protein_g"] - (already["protein_g"] + prot)

    return {
        "score": max(15, min(100, score)),
        "meal_budgets": {
            "calories": round(meal_kcal_budget),
            "protein_g": round(meal_prot_target),
            "carb_g": round(meal_carb_budget),
            "fat_g": round(meal_fat_budget),
            "fibre_g": round(meal_fibre_target),
        },
        "remaining_after_meal": {
            "calories": round(rem_kcal),
            "protein_g": round(rem_prot, 1),
        },
        "strengths": strengths,
        "watchouts": watchouts,
        "actions": actions,
    }


def generate_rule_based_coaching(
    items: list[dict[str, Any]],
    meal_totals: dict[str, float],
    evaluation: dict[str, Any],
    profile: dict[str, Any],
    recommended_df: pd.DataFrame,
) -> str:
    """Produce structured, actionable personal diet coach feedback without needing an API key."""
    dish_summary = ", ".join(
        f"{it['quantity']:g} {it['servings_unit']} {it['food_name']}"
        if it["mode"] == "serving"
        else f"{it['grams']:g}g {it['food_name']}"
        for it in items
    )
    goal = profile["goal"]
    meal_type = profile["meal_type"]
    score = evaluation["score"]

    lines = [
        f"### Coach Verdict for Your {meal_type} (Fit Score: **{score}/100**)",
        f"You're having **{dish_summary}** totaling **{meal_totals['energy_kcal']:.0f} kcal** "
        f"(**{meal_totals['protein_g']:.1f}g protein**, **{meal_totals['carb_g']:.1f}g carbs**, "
        f"**{meal_totals['fat_g']:.1f}g fat**, **{meal_totals['fibre_g']:.1f}g fiber**) for your **{goal}** goal.",
        "",
        "**What Works Well:**",
    ]
    for s in evaluation["strengths"]:
        lines.append(f"- {s}")

    if evaluation["watchouts"]:
        lines.append("\n**What to Watch Out For:**")
        for w in evaluation["watchouts"]:
            lines.append(f"- {w}")

    if evaluation["actions"]:
        lines.append("\n**Coach Adjustments & Pairings:**")
        for a in evaluation["actions"]:
            lines.append(f"- {a}")

    rem_cal = evaluation["remaining_after_meal"]["calories"]
    rem_prot = evaluation["remaining_after_meal"]["protein_g"]
    lines.append("\n**Rest of Your Day:**")
    if rem_cal >= 0:
        lines.append(
            f"- After this meal, you'll have **~{rem_cal:.0f} kcal** and **~{max(0.0, rem_prot):.1f}g protein** left in today's budget."
        )
    else:
        lines.append(
            f"- This puts you **~{abs(rem_cal):.0f} kcal over** today's calorie target — keep your remaining meals light, protein-focused, and veggie-heavy."
        )

    if not recommended_df.empty:
        top_picks = recommended_df.head(3)
        pick_text = "; ".join(
            f"**{r['food_name']}** ({r['unit_serving_energy_kcal']:.0f} kcal, {r['unit_serving_protein_g']:.1f}g P / {r['servings_unit']})"
            for _, r in top_picks.iterrows()
        )
        lines.append(f"- Smart {profile['dietary_pref']} picks from the Anuvaad database to balance your day: {pick_text}.")

    return "\n".join(lines)


def generate_ai_coaching(
    api_key: str,
    items: list[dict[str, Any]],
    meal_totals: dict[str, float],
    evaluation: dict[str, Any],
    profile: dict[str, Any],
    recommended_df: pd.DataFrame,
    model_name: str = "gpt-4o-mini",
) -> str:
    """Use OpenAI API with strictly grounded Anuvaad facts to generate personal diet coaching."""
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    items_block = "\n".join(
        f"- {it['food_name']} ({it['quantity']:g} {it['servings_unit'] if it['mode']=='serving' else str(it['grams'])+'g'}): "
        f"{it['energy_kcal']:.1f} kcal, Protein {it['protein_g']:.1f}g, Carbs {it['carb_g']:.1f}g, "
        f"Fat {it['fat_g']:.1f}g, Fiber {it['fibre_g']:.1f}g, Free Sugar {it['freesugar_g']:.1f}g, Sodium {it['sodium_mg']:.0f}mg"
        for it in items
    )
    recs_block = "\n".join(
        f"- {r['food_name']} (1 {r['servings_unit']}): {r['unit_serving_energy_kcal']:.0f} kcal, "
        f"P={r['unit_serving_protein_g']:.1f}g, C={r['unit_serving_carb_g']:.1f}g, F={r['unit_serving_fat_g']:.1f}g"
        for _, r in recommended_df.head(5).iterrows()
    )

    system_prompt = (
        "You are DietMate AI, a supportive, evidence-based personal Indian nutritionist and diet coach. "
        "ONLY cite exact numbers provided in the user's meal breakdown and database recommendations — never invent nutrition values. "
        "Be practical, culturally fluent in Indian home/restaurant meals, and concise with clear headings and bullet points."
    )
    user_prompt = (
        f"User Profile:\n"
        f"- Goal: {profile['goal']}\n"
        f"- Dietary preference: {profile['dietary_pref']}\n"
        f"- Allergies/Notes: {profile.get('notes') or 'None'}\n"
        f"- Meal type: {profile['meal_type']}\n"
        f"- Daily targets: {profile['targets']['calories']} kcal, {profile['targets']['protein_g']}g protein, "
        f"{profile['targets']['carb_g']}g carbs, {profile['targets']['fat_g']}g fat, {profile['targets']['fibre_g']}g fiber\n"
        f"- Remaining after this meal: {evaluation['remaining_after_meal']['calories']} kcal, "
        f"{evaluation['remaining_after_meal']['protein_g']}g protein\n\n"
        f"Analyzed Meal Items (Anuvaad INDB verified):\n{items_block}\n\n"
        f"Meal Total: {meal_totals['energy_kcal']:.1f} kcal | P: {meal_totals['protein_g']:.1f}g | "
        f"C: {meal_totals['carb_g']:.1f}g | F: {meal_totals['fat_g']:.1f}g | Fiber: {meal_totals['fibre_g']:.1f}g | "
        f"Free Sugar: {meal_totals['freesugar_g']:.1f}g | Sodium: {meal_totals['sodium_mg']:.0f}mg\n"
        f"Meal Fit Score: {evaluation['score']}/100\n\n"
        f"Top Goal-Matched Indian Dishes from Anuvaad DB:\n{recs_block}\n\n"
        "Provide:\n"
        "1. Quick Meal Assessment for their specific goal\n"
        "2. Exact Portion or Pairing Tweaks (using the verified items/recommendations)\n"
        "3. What to focus on for the rest of today."
    )

    resp = client.chat.completions.create(
        model=model_name,
        temperature=0.4,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content or ""


def answer_coach_question(
    question: str,
    chat_history: list[dict[str, str]],
    items: list[dict[str, Any]],
    meal_totals: dict[str, float],
    evaluation: dict[str, Any],
    profile: dict[str, Any],
    recommended_df: pd.DataFrame,
    api_key: str = "",
    model_name: str = "gpt-4o-mini",
) -> str:
    """Answer follow-up coaching questions via OpenAI (if key provided) or grounded rule-based logic."""
    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            context = (
                f"User goal: {profile['goal']}, diet: {profile['dietary_pref']}, notes: {profile.get('notes') or 'None'}. "
                f"Daily targets: {profile['targets']}. "
                f"Current meal: {[ (i['food_name'], i['energy_kcal'], i['protein_g'], i['carb_g']) for i in items ]}, "
                f"Total: {meal_totals}. Remaining today: {evaluation['remaining_after_meal']}. "
                f"Top DB recs: {recommended_df.head(5).to_dict(orient='records') if not recommended_df.empty else []}."
            )
            messages: list[dict[str, str]] = [
                {
                    "role": "system",
                    "content": (
                        "You are DietMate AI, the user's personal diet coach. Answer concisely using ONLY verified numbers "
                        "from the context below and practical Indian nutrition guidance.\n\nContext:\n" + context
                    ),
                }
            ]
            for msg in chat_history[-6:]:
                messages.append({"role": msg["role"], "content": msg["content"]})
            messages.append({"role": "user", "content": question})

            resp = client.chat.completions.create(model=model_name, temperature=0.4, messages=messages)
            ai_reply = (resp.choices[0].message.content or "").strip()
            if ai_reply:
                return ai_reply
        except Exception:
            pass

    # Grounded local Q&A fallback
    q = question.lower()
    rem_cal = evaluation["remaining_after_meal"]["calories"]
    rem_prot = evaluation["remaining_after_meal"]["protein_g"]
    top_names = (
        ", ".join(
            f"{r['food_name']} ({r['unit_serving_energy_kcal']:.0f} kcal, {r['unit_serving_protein_g']:.1f}g P)"
            for _, r in recommended_df.head(3).iterrows()
        )
        if not recommended_df.empty
        else "curd, dal, or sautéed vegetables"
    )

    if any(w in q for w in ["protein", "muscle", "gym", "workout"]):
        return (
            f"Your current meal gives **{meal_totals['protein_g']:.1f}g protein** out of your daily **{profile['targets']['protein_g']}g** target "
            f"(**{max(0.0, rem_prot):.1f}g** left for today). To boost protein within your **{profile['dietary_pref']}** plan, "
            f"consider: {top_names}."
        )
    if any(w in q for w in ["dinner", "next", "eat", "recommend", "suggest", "swap", "pair"]):
        return (
            f"With **~{max(0.0, rem_cal):.0f} kcal** and **~{max(0.0, rem_prot):.1f}g protein** remaining for your **{profile['goal']}** goal, "
            f"your best {profile['dietary_pref']} options from Anuvaad INDB are: {top_names}."
        )
    if any(w in q for w in ["calorie", "weight", "fat", "portion", "less", "reduce"]):
        return (
            f"This meal is **{meal_totals['energy_kcal']:.0f} kcal** ({meal_totals['fat_g']:.1f}g fat) against a **{profile['meal_type'].lower()}** "
            f"budget of **~{evaluation['meal_budgets']['calories']} kcal**. Trimming carb-heavy or fried portions by 25–30% and adding high-fiber vegetables "
            f"is the easiest way to stay in a deficit."
        )
    if any(w in q for w in ["sugar", "diabet", "carb", "gi", "glucose"]):
        return (
            f"This meal has **{meal_totals['carb_g']:.1f}g carbs**, **{meal_totals['freesugar_g']:.1f}g free sugar**, and **{meal_totals['fibre_g']:.1f}g fiber**. "
            f"Eating fiber/protein first and keeping portions moderate helps keep post-meal blood sugar steady."
        )

    return (
        f"For your **{profile['goal']}** goal ({profile['targets']['calories']} kcal / {profile['targets']['protein_g']}g protein daily): "
        f"this meal scores **{evaluation['score']}/100** (**{meal_totals['energy_kcal']:.0f} kcal**, **{meal_totals['protein_g']:.1f}g protein**, "
        f"**{meal_totals['carb_g']:.1f}g carbs**). Best next picks: {top_names}."
    )


def build_coach_gameplan(
    dish_profile: dict[str, Any],
    goal: str,
    dietary_pref: str,
    recommended_df: pd.DataFrame,
    custom_goal_note: str = "",
    api_key: str = "",
) -> dict[str, Any]:
    """Generate a short, exciting, actionable game plan for a 100g dish profile."""
    kcal = dish_profile["energy_kcal"]
    prot = dish_profile["protein_g"]
    carb = dish_profile["carb_g"]
    fat = dish_profile["fat_g"]
    fibre = dish_profile["fibre_g"]
    sugar = dish_profile["freesugar_g"]
    sodium = dish_profile["sodium_mg"]

    score = 78
    actions: list[str] = []

    if goal == "Lose Fat":
        if kcal <= 140 and prot >= 5:
            score = 92
            headline = f"Light & lean at {kcal:.0f} kcal/100g — great fit for fat loss!"
        elif kcal <= 230:
            score = 76
            headline = f"Solid choice ({kcal:.0f} kcal/100g) — watch portion size & boost protein."
        else:
            score = 54
            headline = f"Calorie-dense ({kcal:.0f} kcal/100g) — keep it to a half portion."
        if prot < 8:
            actions.append(f"Protein is only **{prot:.1f}g/100g** — pair with curd, sprouts, or grilled paneer/eggs to stay full longer.")
        if fibre < 3:
            actions.append(f"Add a bowl of raw salad or green sabzi (+fiber) so you feel satisfied on fewer calories.")
        if kcal > 220:
            actions.append(f"Cap your serving around **100–120g** and skip extra ghee, butter, or sugary drinks.")

    elif goal == "Build Muscle":
        if prot >= 10:
            score = 92
            headline = f"Protein-packed ({prot:.1f}g/100g) — awesome fuel for muscle recovery!"
        elif prot >= 5:
            score = 74
            headline = f"Moderate protein ({prot:.1f}g/100g) — add one high-protein side."
        else:
            score = 52
            headline = f"Mostly carbs/energy ({prot:.1f}g protein/100g) — needs a protein boost."
        if prot < 12:
            if dietary_pref in ("Vegetarian", "Vegan"):
                actions.append("Boost protein by adding **paneer, tofu, soy chunks, roasted chana, or thick dal** (+12–18g protein).")
            else:
                actions.append("Add **2 boiled eggs, grilled chicken, or Greek yogurt/curd** (+12–20g protein) alongside this.")
        actions.append(f"Pair with **150–200g** total portion post-workout if your daily calories allow.")

    elif goal == "Control Sugar":
        if carb <= 15 and sugar <= 3 and fibre >= 2:
            score = 92
            headline = f"Blood-sugar friendly ({carb:.1f}g carbs, {sugar:.1f}g sugar/100g)!"
        elif carb <= 28 and sugar <= 6:
            score = 74
            headline = f"Moderate carbs ({carb:.1f}g/100g) — slow down absorption with fiber."
        else:
            score = 50
            headline = f"High glycemic load ({carb:.1f}g carbs, {sugar:.1f}g sugar/100g) — portion control needed."
        actions.append("Eat a small **cucumber/tomato salad or dal** *before* this dish to flatten the glucose spike.")
        if sugar > 4 or carb > 25:
            actions.append("Stick to **100g or less** and take a **10–15 min walk** right after eating.")
        if prot < 7:
            actions.append(f"Protein is {prot:.1f}g/100g — pair with unsweetened curd, paneer, or nuts.")

    elif goal == "Heart Health":
        if fat <= 7 and sodium <= 450 and fibre >= 2.5:
            score = 91
            headline = f"Heart-smart profile ({fat:.1f}g fat, {fibre:.1f}g fiber/100g)!"
        elif fat <= 14:
            score = 74
            headline = f"Okay in moderation ({fat:.1f}g fat/100g) — balance with veggies."
        else:
            score = 52
            headline = f"Rich in fat ({fat:.1f}g/100g) — keep portions light & skip fried sides."
        if fat > 10:
            actions.append("Skip extra butter/ghee/pickles and balance your next meal with steamed or lightly sautéed greens.")
        if fibre < 3:
            actions.append(f"Fiber is {fibre:.1f}g/100g — add oats, dal, or leafy veggies to support cholesterol health.")
        actions.append(f"Sodium is **{sodium:.0f} mg/100g** — avoid adding table salt or papad on the side.")

    else:  # Stay Balanced
        score = 84 if (prot >= 4 and fat <= 15) else 72
        headline = f"Balanced fuel at {kcal:.0f} kcal/100g ({prot:.1f}g P · {carb:.1f}g C · {fat:.1f}g F)."
        if prot < 7:
            actions.append("Round out your plate with **curd, dal, or eggs** so protein hits ~20–25% of your meal.")
        if fibre < 3:
            actions.append("Toss in a quick **salad or fruit** for micronutrients and gut health.")
        actions.append("Aim for a **150–200g** meal portion and stay hydrated.")

    actions = actions[:2]
    if not recommended_df.empty:
        top_pick = recommended_df.iloc[0]
        actions.append(
            f"Best next pairing/swap: **{top_pick['food_name']}** "
            f"({top_pick['energy_kcal']:.0f} kcal, {top_pick['protein_g']:.1f}g P per 100g)."
        )

    if custom_goal_note.strip():
        actions.append(f"Note check (**{custom_goal_note.strip()}**): keep portions aligned with your personal dietary note.")

    if api_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            prompt = (
                f"Dish: {dish_profile['food_name']} (per 100g: {kcal} kcal, {prot}g protein, {carb}g carbs, {fat}g fat, {fibre}g fiber). "
                f"Ingredients: {', '.join(dish_profile['ingredients'])}. "
                f"User goal: {goal}. Diet: {dietary_pref}. Extra note: {custom_goal_note or 'None'}. "
                "Write 1 energetic 12-word headline and 3 short bullet tips (each under 18 words) telling the user exactly what to do to match their target. "
                "Only use the numbers above. Keep it fun, direct, and motivating."
            )
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.5,
                messages=[{"role": "user", "content": prompt}],
            )
            ai_text = (resp.choices[0].message.content or "").strip()
            if ai_text:
                return {"score": score, "headline": headline, "actions": actions, "ai_markdown": ai_text}
        except Exception:
            pass

    return {"score": score, "headline": headline, "actions": actions, "ai_markdown": ""}

