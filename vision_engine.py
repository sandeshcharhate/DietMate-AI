"""Computer vision inference: hybrid CLIP universal food recognizer + Faster R-CNN localizer + optional OpenAI Vision."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
from collections import defaultdict
from typing import Any

# Skip TensorFlow import inside transformers for fast startup
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import nms

from nutrition_db import CATEGORY_TO_DB_NAME, get_clip_food_pool

MODEL_PATH = os.path.join("models", "dietmate_vision_weights.pth")
CLIP_CACHE_PATH = os.path.join("models", "clip_food_embeddings.pt")
PROTO_CACHE_PATH = os.path.join("models", "clip_food_prototypes.pt")
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
GDRIVE_FILE_ID = "1Oto9knPSlmNyEnnwwFSkRfpC1YUuuWGd"

CUSTOM_CATEGORIES: dict[int, str] = {
    1: "Chicken_Curry",
    2: "Plain_Omelette",
    3: "Spinach_Paneer",
    4: "Appam",
    5: "Avial",
    6: "Banana_Chips",
    7: "Chapati_Roti",
    8: "Chocolate_Cake",
    9: "Fruit_Salad",
    10: "Idli",
    11: "Kulfi",
    12: "Marble_Cake",
    13: "Masala_Dosa",
    14: "Masala_Vada",
    15: "Mutton_Biryani",
    16: "Pancake",
    17: "Sambar",
    18: "Uttapam",
    19: "Lemonade",
    20: "Rice_Puttu",
}

BOX_PALETTE = [
    "#2E8B57",
    "#E67E22",
    "#2980B9",
    "#8E44AD",
    "#C0392B",
    "#16A085",
    "#D35400",
    "#2C3E50",
]


def ensure_model_weights(model_path: str = MODEL_PATH) -> str:
    """Download the Faster R-CNN weights from Google Drive if missing locally."""
    if os.path.exists(model_path):
        return model_path

    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    import gdown

    url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
    downloaded = gdown.download(url, model_path, quiet=False)
    if not downloaded or not os.path.exists(model_path):
        raise RuntimeError("Failed to download vision model weights from Google Drive.")
    return model_path


def load_fasterrcnn_model(model_path: str = MODEL_PATH) -> torch.nn.Module:
    """Instantiate Faster R-CNN (21 classes) and load custom trained weights."""
    ensure_model_weights(model_path)
    device = torch.device("cpu")
    num_classes = len(CUSTOM_CATEGORIES) + 1
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    try:
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model


def _extract_feature_tensor(out: Any) -> torch.Tensor:
    """Extract embedding tensor across transformers v4 (Tensor) and v5 (BaseModelOutputWithPooling)."""
    if isinstance(out, torch.Tensor):
        return out
    pooler = getattr(out, "pooler_output", None)
    if isinstance(pooler, torch.Tensor):
        return pooler
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor):
        return out[0]
    raise TypeError(f"Unexpected CLIP feature output type: {type(out)}")


def _load_or_build_visual_prototypes(
    model,
    processor,
    device: torch.device,
    train_img_dir: str = os.path.join("dataset", "train", "images"),
    train_lbl_dir: str = os.path.join("dataset", "train", "labels"),
) -> tuple[list[str], torch.Tensor | None]:
    """Load or build CLIP visual prototype vectors for the 20 core Indian/food classes."""
    if os.path.exists(PROTO_CACHE_PATH):
        try:
            cached = torch.load(PROTO_CACHE_PATH, map_location="cpu", weights_only=True)
            db_names = list(cached.get("db_names", []))
            feats = cached.get("proto_features")
            if db_names and isinstance(feats, torch.Tensor) and feats.shape[0] == len(db_names):
                return db_names, feats.to(device)
        except Exception:
            pass

    if not os.path.isdir(train_img_dir) or not os.path.isdir(train_lbl_dir):
        return [], None

    cat_imgs: dict[str, list[str]] = defaultdict(list)
    for fname in sorted(os.listdir(train_img_dir)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        lbl_path = os.path.join(train_lbl_dir, os.path.splitext(fname)[0] + ".txt")
        if not os.path.exists(lbl_path):
            continue
        with open(lbl_path, "r", encoding="utf-8") as fp:
            cls_ids = [int(line.strip().split()[0]) for line in fp if len(line.strip().split()) == 5]
        if cls_ids and len(set(cls_ids)) == 1:
            cat = CUSTOM_CATEGORIES.get(cls_ids[0] + 1)
            if cat:
                cat_imgs[cat].append(os.path.join(train_img_dir, fname))

    if not cat_imgs:
        return [], None

    db_names: list[str] = []
    proto_list: list[torch.Tensor] = []
    for cat in sorted(cat_imgs.keys()):
        paths = cat_imgs[cat]
        step = max(1, len(paths) // 40)
        sampled = paths[::step][:40]
        imgs = [Image.open(p).convert("RGB") for p in sampled]
        with torch.no_grad():
            inputs = processor(images=imgs, return_tensors="pt", padding=True).to(device)
            feats = _extract_feature_tensor(model.get_image_features(**inputs))
            feats = feats / feats.norm(dim=-1, keepdim=True)
        proto = feats.mean(dim=0)
        proto = proto / proto.norm()
        db_names.append(CATEGORY_TO_DB_NAME.get(cat, cat.replace("_", " ")))
        proto_list.append(proto.cpu())

    proto_features = torch.stack(proto_list, dim=0)
    os.makedirs(os.path.dirname(PROTO_CACHE_PATH) or ".", exist_ok=True)
    torch.save({"db_names": db_names, "proto_features": proto_features}, PROTO_CACHE_PATH)
    return db_names, proto_features.to(device)


def load_clip_recognizer(food_db) -> dict[str, Any] | None:
    """Load CLIP model, text embeddings, and visual prototypes (cached on disk)."""
    try:
        from transformers import CLIPModel, CLIPProcessor
    except ImportError:
        return None

    device = torch.device("cpu")
    try:
        model = CLIPModel.from_pretrained(CLIP_MODEL_ID, local_files_only=True)
        processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID, local_files_only=True)
    except Exception:
        model = CLIPModel.from_pretrained(CLIP_MODEL_ID)
        processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)

    model = model.to(device).eval()

    pool = get_clip_food_pool(food_db)
    food_names = [name for name, _ in pool]
    prompts = [prompt for _, prompt in pool]
    pool_hash = hashlib.md5("\n".join(prompts).encode("utf-8")).hexdigest()

    text_features = None
    if os.path.exists(CLIP_CACHE_PATH):
        try:
            cached = torch.load(CLIP_CACHE_PATH, map_location="cpu", weights_only=True)
            if cached.get("pool_hash") == pool_hash and len(cached.get("food_names", [])) == len(food_names):
                text_features = cached["text_features"].to(device)
        except Exception:
            text_features = None

    if text_features is None and prompts:
        feats_list = []
        with torch.no_grad():
            for i in range(0, len(prompts), 128):
                batch = processor(
                    text=prompts[i : i + 128],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                ).to(device)
                feats = _extract_feature_tensor(model.get_text_features(**batch))
                feats = feats / feats.norm(dim=-1, keepdim=True)
                feats_list.append(feats)
        text_features = torch.cat(feats_list, dim=0)
        os.makedirs(os.path.dirname(CLIP_CACHE_PATH) or ".", exist_ok=True)
        torch.save(
            {
                "pool_hash": pool_hash,
                "food_names": food_names,
                "text_features": text_features.cpu(),
            },
            CLIP_CACHE_PATH,
        )

    proto_db_names, proto_features = _load_or_build_visual_prototypes(model, processor, device)

    return {
        "model": model,
        "processor": processor,
        "device": device,
        "food_names": food_names,
        "text_features": text_features,
        "proto_db_names": proto_db_names,
        "proto_features": proto_features,
    }


def _resize_for_inference(image: Image.Image, max_dim: int = 1024) -> Image.Image:
    """Resize large photos while preserving aspect ratio for fast CPU inference."""
    w, h = image.size
    if max(w, h) <= max_dim:
        return image
    scale = max_dim / float(max(w, h))
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def _encode_clip_image(clip_bundle: dict[str, Any], image: Image.Image) -> torch.Tensor:
    """Return L2-normalized CLIP image embedding."""
    model = clip_bundle["model"]
    processor = clip_bundle["processor"]
    device = clip_bundle["device"]
    inputs = processor(images=image.convert("RGB"), return_tensors="pt").to(device)
    with torch.no_grad():
        img_feats = _extract_feature_tensor(model.get_image_features(**inputs))
        return img_feats / img_feats.norm(dim=-1, keepdim=True)


def _classify_clip_candidates(
    clip_bundle: dict[str, Any],
    image: Image.Image,
    top_k: int = 5,
    img_feats: torch.Tensor | None = None,
) -> list[dict[str, Any]]:
    """Return top-k matching Anuvaad/staple food names and probabilities via CLIP."""
    model = clip_bundle["model"]
    food_names = clip_bundle["food_names"]
    text_features = clip_bundle["text_features"]
    if text_features is None or not food_names:
        return []

    if img_feats is None:
        img_feats = _encode_clip_image(clip_bundle, image)
    with torch.no_grad():
        logit_scale = model.logit_scale.exp()
        probs = (logit_scale * (img_feats @ text_features.T)).softmax(dim=-1)[0]

    k = min(top_k, len(food_names))
    top_vals, top_idxs = probs.topk(k)
    return [
        {
            "category": food_names[int(idx.item())],
            "display_name": food_names[int(idx.item())],
            "confidence": float(val.item()),
        }
        for val, idx in zip(top_vals, top_idxs)
    ]


def _classify_visual_prototypes(
    clip_bundle: dict[str, Any],
    img_feats: torch.Tensor,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], float]:
    """Return top-k prototype matches and peak raw cosine similarity."""
    proto_names = clip_bundle.get("proto_db_names") or []
    proto_features = clip_bundle.get("proto_features")
    if proto_features is None or not proto_names:
        return [], 0.0

    with torch.no_grad():
        vis_sims = (img_feats @ proto_features.T)[0]
        max_sim = float(vis_sims.max().item())
        probs = (25.0 * vis_sims).softmax(dim=-1)

    k = min(top_k, len(proto_names))
    top_vals, top_idxs = probs.topk(k)
    matches = [
        {
            "category": proto_names[int(idx.item())],
            "display_name": proto_names[int(idx.item())],
            "confidence": float(val.item()),
            "raw_sim": float(vis_sims[int(idx.item())].item()),
        }
        for val, idx in zip(top_vals, top_idxs)
    ]
    return matches, max_sim


def detect_food_items(
    model: torch.nn.Module,
    image: Image.Image,
    conf_threshold: float = 0.40,
    iou_threshold: float = 0.45,
) -> dict[str, Any]:
    """Run multi-object Faster R-CNN detection with NMS and draw annotated boxes."""
    resized = _resize_for_inference(image.convert("RGB"))
    device = next(model.parameters()).device
    tensor = torchvision.transforms.ToTensor()(resized).unsqueeze(0).to(device)

    with torch.no_grad():
        prediction = model(tensor)[0]

    boxes = prediction["boxes"].cpu()
    scores = prediction["scores"].cpu()
    labels = prediction["labels"].cpu()

    detections: list[dict[str, Any]] = []
    top_guess: dict[str, Any] | None = None

    if len(scores) > 0:
        best_idx = int(scores.argmax().item())
        best_label_id = int(labels[best_idx].item())
        best_cat = CUSTOM_CATEGORIES.get(best_label_id, "Unknown")
        top_guess = {
            "category": best_cat,
            "display_name": best_cat.replace("_", " "),
            "confidence": float(scores[best_idx].item()),
            "box": [float(v) for v in boxes[best_idx].tolist()],
        }

        keep_mask = scores >= conf_threshold
        filt_boxes = boxes[keep_mask]
        filt_scores = scores[keep_mask]
        filt_labels = labels[keep_mask]

        if len(filt_scores) > 0:
            keep_indices = nms(filt_boxes, filt_scores, iou_threshold)
            for idx in keep_indices.tolist():
                cls_id = int(filt_labels[idx].item())
                cat = CUSTOM_CATEGORIES.get(cls_id)
                if not cat:
                    continue
                detections.append(
                    {
                        "category": cat,
                        "display_name": cat.replace("_", " "),
                        "confidence": float(filt_scores[idx].item()),
                        "box": [float(v) for v in filt_boxes[idx].tolist()],
                    }
                )

    annotated = draw_detections(resized, detections)

    grouped: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = defaultdict(int)
    for det in detections:
        cat = det["category"]
        counts[cat] += 1
        if cat not in grouped or det["confidence"] > grouped[cat]["max_confidence"]:
            grouped[cat] = {
                "category": cat,
                "display_name": det["display_name"],
                "max_confidence": det["confidence"],
                "count": counts[cat],
            }
        else:
            grouped[cat]["count"] = counts[cat]

    aggregated = sorted(grouped.values(), key=lambda x: x["max_confidence"], reverse=True)

    return {
        "detections": detections,
        "aggregated": aggregated,
        "top_guess": top_guess,
        "annotated_image": annotated,
    }


# Core Indian dishes & everyday staples get a slight prior tie-breaker over obscure variants
CORE_DISH_NAMES: set[str] = set(CATEGORY_TO_DB_NAME.values()) | {
    "Banana (Ripe)",
    "Apple (Fresh)",
    "Orange (Fresh)",
    "Mango (Ripe)",
    "Plain Curd / Yogurt (Dahi)",
    "Whole Milk",
    "Paneer (Cottage Cheese)",
    "Grilled Chicken Breast",
    "Whole Wheat Bread",
    "White Bread",
    "Boiled egg (Ubla anda)",
    "Boiled rice (Uble chawal)",
    "Poha",
    "Plain parantha/paratha",
    "Potato samosa (Aloo ka samosa)",
    "Hot tea (Garam Chai)",
    "Instant coffee",
}

RELIABLE_FRCNN_CLASSES: set[str] = {
    "Spinach_Paneer",
    "Idli",
    "Sambar",
    "Kulfi",
    "Chocolate_Cake",
    "Appam",
    "Uttapam",
}


def detect_food_hybrid(
    image: Image.Image,
    frcnn_model: torch.nn.Module | None = None,
    clip_bundle: dict[str, Any] | None = None,
    conf_threshold: float = 0.40,
) -> dict[str, Any]:
    """Recognize Indian & everyday foods via CLIP visual prototypes, zero-shot CLIP, and Faster R-CNN."""
    rgb = _resize_for_inference(image.convert("RGB"))
    frcnn_res = (
        detect_food_items(frcnn_model, rgb, conf_threshold=conf_threshold)
        if frcnn_model is not None
        else {"detections": [], "aggregated": [], "top_guess": None, "annotated_image": rgb}
    )

    if clip_bundle is None:
        candidates: list[dict[str, Any]] = []
        for agg in frcnn_res["aggregated"][:4]:
            db_name = CATEGORY_TO_DB_NAME.get(agg["category"], agg["display_name"])
            candidates.append(
                {
                    "category": db_name,
                    "display_name": db_name,
                    "max_confidence": agg["max_confidence"],
                    "count": agg["count"],
                }
            )
        if not candidates and frcnn_res.get("top_guess"):
            tg = frcnn_res["top_guess"]
            db_name = CATEGORY_TO_DB_NAME.get(tg["category"], tg["display_name"])
            candidates.append(
                {
                    "category": db_name,
                    "display_name": db_name,
                    "max_confidence": tg["confidence"],
                    "count": 1,
                }
            )
        return {
            **frcnn_res,
            "aggregated": candidates,
            "candidates": candidates,
        }

    # 1. Full-image CLIP encoding: visual prototypes (20 core Indian dishes) + 945-way zero-shot text
    full_img_feats = _encode_clip_image(clip_bundle, rgb)
    full_top = _classify_clip_candidates(clip_bundle, rgb, top_k=8, img_feats=full_img_feats)
    proto_top, max_vis_sim = _classify_visual_prototypes(clip_bundle, full_img_feats, top_k=5)

    rank_scores: dict[str, float] = {}
    display_confs: dict[str, float] = {}
    counts: dict[str, int] = defaultdict(int)

    for item in full_top:
        name = item["category"]
        txt_conf = item["confidence"]
        rank_bonus = 0.05 if name in CORE_DISH_NAMES else 0.0
        rank_scores[name] = max(rank_scores.get(name, 0.0), txt_conf + rank_bonus)
        display_confs[name] = max(display_confs.get(name, 0.0), txt_conf)

    # Gate visual prototype contribution by cosine similarity so out-of-domain foods still use open-vocab CLIP
    if proto_top and max_vis_sim >= 0.74:
        # Smooth ramp from 0.75 at sim=0.74 up to 1.0 at sim>=0.84
        vis_strength = min(1.0, 0.75 + (max_vis_sim - 0.74) * 2.5)
        for idx, p_item in enumerate(proto_top):
            name = p_item["category"]
            p_score = p_item["confidence"] * vis_strength
            rank_scores[name] = max(rank_scores.get(name, 0.0), p_score + (0.06 if idx == 0 else 0.0))
            display_confs[name] = max(display_confs.get(name, 0.0), p_item["confidence"])
            if idx == 0:
                counts[name] = max(1, counts[name])

    # 2. Fuse Faster R-CNN bounding boxes (localizing multi-item plates like Idli + Sambar)
    refined_boxes: list[dict[str, Any]] = []
    w, h = rgb.size
    for det in frcnn_res["detections"]:
        x1, y1, x2, y2 = det["box"]
        pad_x = (x2 - x1) * 0.08
        pad_y = (y2 - y1) * 0.08
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(w, int(x2 + pad_x))
        cy2 = min(h, int(y2 + pad_y))
        if cx2 - cx1 < 24 or cy2 - cy1 < 24:
            continue

        crop = rgb.crop((cx1, cy1, cx2, cy2))
        crop_feats = _encode_clip_image(clip_bundle, crop)
        crop_top = _classify_clip_candidates(clip_bundle, crop, top_k=5, img_feats=crop_feats)
        crop_proto, crop_vis_sim = _classify_visual_prototypes(clip_bundle, crop_feats, top_k=3)
        frcnn_db_name = CATEGORY_TO_DB_NAME.get(det["category"], det["display_name"])

        if det["confidence"] >= 0.70:
            chosen_name = frcnn_db_name
            chosen_conf = det["confidence"]
        elif crop_proto and crop_vis_sim >= 0.76:
            # Blend Faster R-CNN detection with visual prototype on the crop
            proto_best = crop_proto[0]
            if proto_best["category"] == frcnn_db_name or det["confidence"] < 0.55:
                chosen_name = proto_best["category"]
                chosen_conf = max(proto_best["confidence"], det["confidence"] if chosen_name == frcnn_db_name else 0.0)
            else:
                chosen_name = frcnn_db_name
                chosen_conf = det["confidence"]
        elif det["confidence"] >= 0.52 and (
            det["category"] in RELIABLE_FRCNN_CLASSES
            or frcnn_db_name in [c["category"] for c in crop_top]
        ):
            chosen_name = frcnn_db_name
            chosen_conf = det["confidence"]
        else:
            chosen_name = crop_top[0]["category"] if crop_top else frcnn_db_name
            chosen_conf = crop_top[0]["confidence"] if crop_top else det["confidence"]

        counts[chosen_name] += 1
        # Reward agreement between Faster R-CNN box and full-image recognition without overriding strong prototypes
        box_weight = 0.45 if det["confidence"] >= 0.75 else 0.28
        rank_scores[chosen_name] = max(rank_scores.get(chosen_name, 0.0), chosen_conf * box_weight)
        display_confs[chosen_name] = max(display_confs.get(chosen_name, 0.0), chosen_conf)
        refined_boxes.append(
            {
                "category": chosen_name,
                "display_name": chosen_name,
                "confidence": chosen_conf,
                "box": det["box"],
            }
        )

    ranked = sorted(rank_scores.items(), key=lambda kv: kv[1], reverse=True)
    candidates = [
        {
            "category": name,
            "display_name": name,
            "max_confidence": min(0.99, display_confs.get(name, score)),
            "count": max(1, counts.get(name, 1)),
        }
        for name, score in ranked[:5]
    ]

    # If a single low-confidence box contradicts a stronger full-image match, align its label
    if len(refined_boxes) == 1 and candidates:
        top_cand = candidates[0]
        if refined_boxes[0]["category"] != top_cand["category"] and refined_boxes[0]["confidence"] < 0.65:
            refined_boxes[0]["category"] = top_cand["category"]
            refined_boxes[0]["display_name"] = top_cand["display_name"]
            refined_boxes[0]["confidence"] = top_cand["max_confidence"]

    annotated = draw_detections(rgb, refined_boxes) if refined_boxes else rgb
    return {
        "detections": refined_boxes,
        "aggregated": candidates,
        "candidates": candidates,
        "top_guess": candidates[0] if candidates else None,
        "annotated_image": annotated,
    }


def draw_detections(image: Image.Image, detections: list[dict[str, Any]]) -> Image.Image:
    """Render bounding boxes and confidence labels onto a copy of the image."""
    canvas = image.copy()
    if not detections:
        return canvas

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    cat_colors: dict[str, str] = {}

    for det in detections:
        cat = det["category"]
        if cat not in cat_colors:
            cat_colors[cat] = BOX_PALETTE[len(cat_colors) % len(BOX_PALETTE)]
        color = cat_colors[cat]
        x1, y1, x2, y2 = det["box"]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        label = f"{det['display_name']} ({det['confidence']:.0%})"
        bbox = draw.textbbox((x1, y1), label, font=font)
        tw = bbox[2] - bbox[0] + 8
        th = bbox[3] - bbox[1] + 6
        ty = max(0, y1 - th)
        draw.rectangle([x1, ty, x1 + tw, ty + th], fill=color)
        draw.text((x1 + 4, ty + 3), label, fill="white", font=font)

    return canvas


def detect_with_openai_vision(
    image: Image.Image,
    api_key: str,
    model_name: str = "gpt-4o-mini",
) -> list[dict[str, Any]]:
    """Use OpenAI multimodal vision to identify any dishes & portion estimates from a meal photo."""
    from openai import OpenAI

    resized = _resize_for_inference(image.convert("RGB"), max_dim=1024)
    buf = io.BytesIO()
    resized.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

    client = OpenAI(api_key=api_key)
    prompt = (
        "Identify all visible food and drink items in this meal photo, especially Indian dishes. "
        "Respond ONLY with a valid JSON object of the form "
        '{"items": [{"name": "dish name", "servings": 1.0, "unit_hint": "bowl/piece/dosa/chapati/glass/plate", "confidence": 0.9}]}. '
        "Keep dish names concise and standard (e.g. 'Chapati/Roti', 'Spinach paneer (Palak paneer)', 'Idli', 'Sambar', 'Plain rice', 'Dal tadka')."
    )

    resp = client.chat.completions.create(
        model=model_name,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    )
    raw = resp.choices[0].message.content or "{}"
    parsed = json.loads(raw)
    items = parsed.get("items", [])
    cleaned: list[dict[str, Any]] = []
    for item in items:
        name = str(item.get("name", "")).strip()
        if not name:
            continue
        try:
            servings = max(0.25, float(item.get("servings", 1.0)))
        except (TypeError, ValueError):
            servings = 1.0
        try:
            conf = min(1.0, max(0.0, float(item.get("confidence", 0.85))))
        except (TypeError, ValueError):
            conf = 0.85
        cleaned.append(
            {
                "category": name,
                "display_name": name,
                "max_confidence": conf,
                "count": servings,
                "unit_hint": str(item.get("unit_hint", "")),
            }
        )
    return cleaned
