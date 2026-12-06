"""DietMate AI — Sleek, engaging per-100g food analyzer & personal diet coach."""

from __future__ import annotations

import hashlib
import html
import os
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from diet_coach import answer_coach_question, build_coach_gameplan
from nutrition_db import (
    find_food_row,
    get_per_100g_profile,
    load_food_database,
    recommend_foods,
    search_foods,
)
from vision_engine import (
    detect_food_hybrid,
    detect_with_openai_vision,
    load_clip_recognizer,
    load_fasterrcnn_model,
)

st.set_page_config(
    page_title="DietMate AI — Personal Diet Coach",
    page_icon="🥗",
    layout="centered",
    initial_sidebar_state="collapsed",
)

GOAL_OPTIONS = {
    "🔥 Lose Fat": "Lose Fat",
    "💪 Build Muscle": "Build Muscle",
    "🩸 Control Sugar": "Control Sugar",
    "❤️ Heart Health": "Heart Health",
    "⚖️ Stay Balanced": "Stay Balanced",
}

GOAL_TO_DB_KEY = {
    "Lose Fat": "Weight Loss",
    "Build Muscle": "Muscle Gain",
    "Control Sugar": "Diabetes Management",
    "Heart Health": "Heart Health",
    "Stay Balanced": "Balanced Maintenance",
}

DIET_OPTIONS = {
    "🥗 Veg": "Vegetarian",
    "🥚 Egg": "Eggetarian",
    "🍗 Non-Veg": "Non-Vegetarian",
    "🌱 Vegan": "Vegan",
}

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 920px;
}
.hero-banner {
    background: linear-gradient(135deg, #0f766e 0%, #16a34a 55%, #22c55e 100%);
    padding: 1.25rem 1.5rem;
    border-radius: 18px;
    color: #ffffff;
    margin-bottom: 1.1rem;
    box-shadow: 0 10px 25px rgba(22, 163, 74, 0.18);
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.02em;
}
.hero-sub {
    margin: 0.25rem 0 0 0;
    font-size: 0.98rem;
    opacity: 0.94;
}
.ing-pill {
    display: inline-block;
    background: #ecfdf5;
    color: #065f46;
    border: 1px solid #a7f3d0;
    border-radius: 999px;
    padding: 0.25rem 0.7rem;
    margin: 0.2rem 0.28rem 0.2rem 0;
    font-size: 0.84rem;
    font-weight: 600;
}
.score-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.38rem 0.85rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.9rem;
    margin-bottom: 0.65rem;
}
.score-high { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
.score-mid  { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
.score-low  { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
.macro-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.55rem;
    margin: 0.55rem 0 0.8rem 0;
}
.macro-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 0.65rem 0.45rem;
    text-align: center;
}
.macro-val {
    font-size: 1.2rem;
    font-weight: 800;
    color: #0f172a;
    line-height: 1.15;
}
.macro-lbl {
    font-size: 0.76rem;
    color: #64748b;
    margin-top: 0.2rem;
    font-weight: 600;
}
.split-bar {
    display: flex;
    height: 11px;
    border-radius: 999px;
    overflow: hidden;
    background: #e2e8f0;
    margin: 0.4rem 0 0.3rem 0;
}
.coach-box {
    background: linear-gradient(180deg, #f0fdf4 0%, #ffffff 100%);
    border: 1px solid #bbf7d0;
    border-left: 5px solid #16a34a;
    border-radius: 14px;
    padding: 1rem 1.15rem;
    margin: 0.85rem 0;
}
.rec-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 14px;
    padding: 0.75rem 0.9rem;
    height: 100%;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}
.rec-title {
    font-weight: 700;
    color: #0f172a;
    font-size: 0.94rem;
    margin-bottom: 0.35rem;
}
.rec-macros {
    font-size: 0.82rem;
    color: #475569;
}
@media (max-width: 640px) {
    .macro-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
</style>
"""


@st.cache_data
def get_food_db() -> pd.DataFrame:
    return load_food_database()


@st.cache_resource
def get_vision_model():
    try:
        return load_fasterrcnn_model()
    except Exception:
        return None


@st.cache_resource
def get_clip_model(_food_db: pd.DataFrame):
    return load_clip_recognizer(_food_db)


def _get_openai_key() -> str:
    try:
        val = st.secrets.get("OPENAI_API_KEY", "")
        if val:
            return str(val)
    except Exception:
        pass
    return os.environ.get("OPENAI_API_KEY", "")


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "last_sig": None,
        "det_res": None,
        "selected_dish": None,
        "coach_chat": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _render_macro_card(dish: dict[str, Any], score: int, goal: str) -> None:
    if score >= 85:
        badge_cls, badge_icon = "score-high", "⚡"
    elif score >= 68:
        badge_cls, badge_icon = "score-mid", "✨"
    else:
        badge_cls, badge_icon = "score-low", "⚠️"

    p_pct = dish["protein_pct"]
    c_pct = dish["carb_pct"]
    f_pct = max(0, 100 - p_pct - c_pct)

    card_html = f"""
    <div>
      <span class="score-badge {badge_cls}">{badge_icon} {score}/100 Fit for {html.escape(goal)}</span>
      <div style="font-size:0.85rem;opacity:0.85;font-weight:600;">Nutrition per 100g of {html.escape(dish['food_name'])}</div>
      <div class="macro-grid">
        <div class="macro-card"><div class="macro-val">{dish['energy_kcal']:.0f}</div><div class="macro-lbl">🔥 kcal</div></div>
        <div class="macro-card"><div class="macro-val">{dish['protein_g']:.1f}g</div><div class="macro-lbl">🍗 Protein</div></div>
        <div class="macro-card"><div class="macro-val">{dish['carb_g']:.1f}g</div><div class="macro-lbl">🍞 Carbs</div></div>
        <div class="macro-card"><div class="macro-val">{dish['fat_g']:.1f}g</div><div class="macro-lbl">🥑 Fat</div></div>
        <div class="macro-card"><div class="macro-val">{dish['fibre_g']:.1f}g</div><div class="macro-lbl">🌾 Fiber</div></div>
      </div>
      <div class="split-bar">
        <div style="width:{p_pct}%;background:#16a34a;" title="Protein {p_pct}%"></div>
        <div style="width:{c_pct}%;background:#f59e0b;" title="Carbs {c_pct}%"></div>
        <div style="width:{f_pct}%;background:#3b82f6;" title="Fat {f_pct}%"></div>
      </div>
      <div style="font-size:0.78rem;opacity:0.85;">
        🟢 Protein <b>{p_pct}%</b> &nbsp;·&nbsp; 🟡 Carbs <b>{c_pct}%</b> &nbsp;·&nbsp; 🔵 Fat <b>{f_pct}%</b>
        &nbsp;·&nbsp; Sugar {dish['freesugar_g']:.1f}g &nbsp;·&nbsp; Sodium {dish['sodium_mg']:.0f}mg
      </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)


def main() -> None:
    _init_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    food_db = get_food_db()

    st.markdown(
        """
        <div class="hero-banner">
          <div class="hero-title">🥗 DietMate AI</div>
          <div class="hero-sub">Share a meal pic → see ingredients & exact nutrition per 100g → get your coach's game plan.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if food_db.empty:
        st.error("Nutrition database `data/Anuvaad_INDB_2024.11.xlsx` was not found.")
        return

    # --- 1. Zero-friction 2-Tap Target Bar ---
    t_col1, t_col2, t_col3 = st.columns([2.2, 1.5, 0.7])
    with t_col1:
        goal_pill = st.pills(
            "Your Goal",
            list(GOAL_OPTIONS.keys()),
            default="🔥 Lose Fat",
            selection_mode="single",
        )
        goal = GOAL_OPTIONS[goal_pill or "🔥 Lose Fat"]
    with t_col2:
        diet_pill = st.pills(
            "Diet",
            list(DIET_OPTIONS.keys()),
            default="🥗 Veg",
            selection_mode="single",
        )
        dietary_pref = DIET_OPTIONS[diet_pill or "🥗 Veg"]
    with t_col3:
        st.write("")
        with st.popover("🎯 Target"):
            custom_kcal = st.number_input("Daily kcal", 1000, 4500, 2000, 50)
            custom_prot = st.number_input("Daily protein (g)", 30, 300, 110, 5)
            custom_note = st.text_input("Avoid / note", placeholder="e.g. no paneer, PCOS")

    api_key = _get_openai_key()

    # --- 2. Photo Upload (or quick fallback search) ---
    up_col, cam_col = st.columns([3, 1])
    with up_col:
        uploaded_file = st.file_uploader(
            "📸 Drop or choose a meal photo",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="visible",
        )
    with cam_col:
        st.write("")
        with st.popover("📷 Camera"):
            camera_file = st.camera_input("Snap meal")

    active_file = uploaded_file or camera_file
    det_res: dict[str, Any] | None = None
    active_row: pd.Series | None = None

    if active_file is not None:
        raw_bytes = active_file.getvalue()
        sig = hashlib.md5(raw_bytes).hexdigest()
        image = ImageOps.exif_transpose(Image.open(active_file)).convert("RGB")

        if st.session_state["last_sig"] != sig:
            with st.spinner("Scanning your meal..."):
                if api_key:
                    try:
                        ai_items = detect_with_openai_vision(image, api_key)
                        det_res = {
                            "aggregated": ai_items,
                            "candidates": ai_items,
                            "top_guess": ai_items[0] if ai_items else None,
                            "annotated_image": image,
                        }
                    except Exception:
                        cv_model = get_vision_model()
                        clip_bundle = get_clip_model(food_db)
                        det_res = detect_food_hybrid(image, frcnn_model=cv_model, clip_bundle=clip_bundle)
                else:
                    cv_model = get_vision_model()
                    clip_bundle = get_clip_model(food_db)
                    det_res = detect_food_hybrid(image, frcnn_model=cv_model, clip_bundle=clip_bundle)

                st.session_state["det_res"] = det_res
                st.session_state["last_sig"] = sig
                st.session_state["coach_chat"] = []

                if det_res["aggregated"]:
                    first_row = find_food_row(food_db, det_res["aggregated"][0]["category"])
                    st.session_state["selected_dish"] = str(first_row["food_name"]) if first_row is not None else None
                elif det_res.get("top_guess"):
                    guess_row = find_food_row(food_db, det_res["top_guess"]["category"])
                    st.session_state["selected_dish"] = str(guess_row["food_name"]) if guess_row is not None else None

        det_res = st.session_state["det_res"]

        # Show top visual candidates as 1-tap pills (multi-item plates or close variations)
        if det_res and len(det_res["aggregated"]) > 1:
            detected_names = []
            for d in det_res["aggregated"][:4]:
                r = find_food_row(food_db, d["category"])
                if r is not None and str(r["food_name"]) not in detected_names:
                    detected_names.append(str(r["food_name"]))
            if len(detected_names) > 1:
                picked = st.pills(
                    "Top visual matches (tap to switch)",
                    detected_names,
                    default=st.session_state["selected_dish"] if st.session_state["selected_dish"] in detected_names else detected_names[0],
                    selection_mode="single",
                )
                if picked and picked != st.session_state["selected_dish"]:
                    st.session_state["selected_dish"] = picked
                    st.session_state["coach_chat"] = []

    else:
        with st.expander("No photo right now? Search any Indian dish"):
            q = st.text_input("Dish name", placeholder="e.g. Masala dosa, Chapati, Paneer, Idli")
            hits = search_foods(food_db, q, limit=15)
            if not hits.empty:
                picked = st.selectbox("Select dish", hits["food_name"].tolist())
                if st.button("Analyze Dish"):
                    st.session_state["selected_dish"] = picked
                    st.session_state["det_res"] = None
                    st.session_state["last_sig"] = None
                    st.session_state["coach_chat"] = []

    if st.session_state["selected_dish"]:
        active_row = find_food_row(food_db, st.session_state["selected_dish"])

    if active_row is None:
        st.info("Upload a meal photo above to see its ingredients, nutrition per 100g, and your personalized game plan.")
        return

    dish_profile = get_per_100g_profile(active_row)
    rec_df = recommend_foods(
        food_db,
        goal=GOAL_TO_DB_KEY[goal],
        dietary_pref=dietary_pref,
        avoid_keywords=custom_note,
        remaining_kcal=float(custom_kcal),
        remaining_protein_g=float(custom_prot),
        top_n=3,
    )
    gameplan = build_coach_gameplan(
        dish_profile=dish_profile,
        goal=goal,
        dietary_pref=dietary_pref,
        recommended_df=rec_df,
        custom_goal_note=custom_note,
        api_key=api_key,
    )

    # --- 3. Visual Dish Reveal: Photo + Ingredients + Per-100g Macros ---
    col_left, col_right = st.columns([1, 1.45], gap="medium")
    with col_left:
        if det_res is not None:
            st.image(det_res["annotated_image"], width="stretch")
            matched_cand = next(
                (
                    c
                    for c in det_res.get("aggregated", [])
                    if (r := find_food_row(food_db, c["category"])) is not None
                    and str(r["food_name"]) == dish_profile["food_name"]
                ),
                None,
            )
            if matched_cand is not None:
                st.caption(f"Detected: **{dish_profile['food_name']}** ({matched_cand['max_confidence']:.0%} match)")
            elif det_res.get("top_guess") and str(det_res["top_guess"].get("category", "")) == dish_profile["food_name"]:
                tg = det_res["top_guess"]
                st.caption(f"Closest visual match: **{dish_profile['food_name']}** ({tg.get('confidence', tg.get('max_confidence', 0.0)):.0%})")
            else:
                st.caption(f"Selected dish: **{dish_profile['food_name']}**")
        else:
            st.markdown(f"### 🍽️ {dish_profile['food_name']}")

        ing_pills = "".join(f'<span class="ing-pill">{html.escape(ing)}</span>' for ing in dish_profile["ingredients"])
        st.markdown(f"**What's inside (per 100g):**<br>{ing_pills}", unsafe_allow_html=True)

        with st.popover("Wrong dish? Switch"):
            alt_q = st.text_input("Search dish", key="switch_q")
            alt_hits = search_foods(food_db, alt_q, limit=15)
            if not alt_hits.empty:
                new_dish = st.selectbox("Pick dish", alt_hits["food_name"].tolist(), key="switch_sel")
                if st.button("Update Dish"):
                    st.session_state["selected_dish"] = new_dish
                    st.session_state["coach_chat"] = []
                    st.rerun()

    with col_right:
        _render_macro_card(dish_profile, gameplan["score"], goal)
        if dish_profile["has_frying_oil_anomaly"]:
            st.caption("ℹ️ Note: Anuvaad's raw fried-snack recipe includes total pan oil, so fat/kcal may read high.")

    # --- 4. Coach's Game Plan (Short, Punchy, Actionable) ---
    if gameplan["ai_markdown"]:
        st.markdown('<div class="coach-box"><b>🎯 Your Personal Coach Game Plan</b></div>', unsafe_allow_html=True)
        st.markdown(gameplan["ai_markdown"])
    else:
        import re
        escaped_bullets = [html.escape(a) for a in gameplan["actions"]]
        bullets = "".join(f"<li style='margin-bottom:0.35rem;'>{a}</li>" for a in escaped_bullets)
        bullets_html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", bullets)
        bullets_html = re.sub(r"\*(.+?)\*", r"<i>\1</i>", bullets_html)
        st.markdown(
            f"""
            <div class="coach-box">
              <div style="font-weight:800;font-size:1.05rem;color:#14532d;margin-bottom:0.45rem;">
                🎯 {html.escape(gameplan['headline'])}
              </div>
              <ul style="margin:0;padding-left:1.2rem;color:#1e293b;font-size:0.93rem;">
                {bullets_html}
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # --- 5. 3 Compact Power Pairings / Swaps (per 100g) ---
    if not rec_df.empty:
        st.markdown(f"**⚡ Smart {dietary_pref} Picks for {goal} (per 100g)**")
        rec_cols = st.columns(min(3, len(rec_df)))
        for idx, (_, row) in enumerate(rec_df.head(3).iterrows()):
            with rec_cols[idx]:
                st.markdown(
                    f"""
                    <div class="rec-card">
                      <div class="rec-title">{html.escape(str(row['food_name']))}</div>
                      <div class="rec-macros">
                        🔥 <b>{row['energy_kcal']:.0f} kcal</b> · 🍗 <b>{row['protein_g']:.1f}g</b> P<br>
                        🍞 {row['carb_g']:.1f}g C · 🌾 {row['fibre_g']:.1f}g Fiber
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # --- 6. 1-Tap Quick Questions & Interactive Coach Chat ---
    st.write("")
    q_cols = st.columns(3)
    quick_prompt = None
    if q_cols[0].button("⚡ How to add protein?", width="stretch"):
        quick_prompt = "How can I add more protein to this meal?"
    if q_cols[1].button("🔥 How much should I eat?", width="stretch"):
        quick_prompt = "What portion size should I eat to match my target?"
    if q_cols[2].button("🌙 What to eat next?", width="stretch"):
        quick_prompt = "What should I eat for my next meal?"

    for msg in st.session_state["coach_chat"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    typed_q = st.chat_input("Ask your coach anything...")
    user_q = quick_prompt or typed_q

    if user_q:
        st.session_state["coach_chat"].append({"role": "user", "content": user_q})
        profile_ctx = {
            "goal": GOAL_TO_DB_KEY[goal],
            "dietary_pref": dietary_pref,
            "meal_type": "Meal",
            "notes": custom_note,
            "targets": {"calories": custom_kcal, "protein_g": custom_prot},
        }
        eval_ctx = {
            "score": gameplan["score"],
            "meal_budgets": {"calories": round(custom_kcal * 0.30)},
            "remaining_after_meal": {
                "calories": round(custom_kcal - dish_profile["energy_kcal"]),
                "protein_g": round(custom_prot - dish_profile["protein_g"], 1),
            },
        }
        reply = answer_coach_question(
            question=user_q,
            chat_history=st.session_state["coach_chat"][:-1],
            items=[dish_profile],
            meal_totals=dish_profile,
            evaluation=eval_ctx,
            profile=profile_ctx,
            recommended_df=rec_df,
            api_key=api_key,
        )
        st.session_state["coach_chat"].append({"role": "assistant", "content": reply})
        st.rerun()


if __name__ == "__main__":
    main()
