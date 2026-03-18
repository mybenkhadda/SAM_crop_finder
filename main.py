import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
import streamlit as st
from PIL import Image, ImageDraw
from shapely.geometry import Polygon
from skimage import measure
from ultralytics import SAM
from streamlit_drawable_canvas import st_canvas


# =========================
# CONFIG
# =========================
DATA_DIR = Path("Raw_Vol2_512_Context")
MODEL_PATH = "sam2.1_b.pt"
OUTPUT_JSONL = Path("sam2_training_labels.jsonl")
TARGET_BANDS = [1, 2, 3]
MIN_COMPONENT_AREA = 25
RANDOM_SEED = 42

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

st.set_page_config(layout="wide")
st.title("SAM2 Parcel Annotation")


# =========================
# HELPERS
# =========================
@st.cache_resource
def load_model():
    return SAM(MODEL_PATH)


def stretch_to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, None]

    out = np.zeros_like(arr, dtype=np.uint8)

    for b in range(arr.shape[2]):
        band = arr[:, :, b]
        valid = np.isfinite(band)
        if not np.any(valid):
            continue

        p2, p98 = np.percentile(band[valid], [2, 98])
        if p98 <= p2:
            p2 = np.nanmin(band[valid])
            p98 = np.nanmax(band[valid])

        if p98 > p2:
            scaled = ((band - p2) / (p98 - p2)).clip(0, 1) * 255
            out[:, :, b] = scaled.astype(np.uint8)

    if out.shape[2] == 1:
        out = np.repeat(out, 3, axis=2)
    elif out.shape[2] == 2:
        out = np.dstack([out, out[:, :, 1:2]])
    elif out.shape[2] > 3:
        out = out[:, :, :3]

    return out


def load_indices_rgb(indices_path: Path, target_bands=None):
    with rasterio.open(indices_path) as src:
        count = src.count
        if target_bands is None:
            bands = [1, 2, 3] if count >= 3 else [1]
        else:
            bands = [b for b in target_bands if 1 <= b <= count]
            if not bands:
                raise ValueError(f"No valid bands in {indices_path}")

        data = src.read(bands)
        transform = src.transform
        crs = src.crs
        h, w = src.height, src.width

    img = np.transpose(data, (1, 2, 0))
    img = stretch_to_uint8(img)
    return img, transform, crs, h, w


def load_binary_datamask(mask_path: Path):
    with rasterio.open(mask_path) as src:
        m = src.read(1)
    return (m > 0).astype(np.uint8)


def find_components(binary_mask, min_area=25):
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    comps = []
    for i in range(1, n_labels):
        x, y, w, h, area = stats[i]
        if area < min_area:
            continue
        cx, cy = centroids[i]
        comps.append({
            "component_id": int(i),
            "bbox": [int(x), int(y), int(x + w), int(y + h)],
            "point": [int(round(cx)), int(round(cy))],
            "area": int(area),
        })
    return comps


def discover_pairs(data_dir: Path):
    pairs = []
    for indices_path in data_dir.rglob("*_indices.tif"):
        mask_path = Path(str(indices_path).replace("_indices.tif", "_datamask.tif"))
        if mask_path.exists():
            pairs.append((indices_path, mask_path))
    return sorted(pairs)


def results_to_binary_mask(results, h, w):
    final_mask = np.zeros((h, w), dtype=np.uint8)
    for r in results:
        if r.masks is None or r.masks.data is None:
            continue
        masks = r.masks.data.cpu().numpy()
        for m in masks:
            final_mask = np.maximum(final_mask, (m > 0.5).astype(np.uint8))
    return final_mask


def largest_polygon_from_mask(mask):
    contours = measure.find_contours(mask.astype(float), 0.5)
    polys = []
    for c in contours:
        coords = [(float(col), float(row)) for row, col in c]
        if len(coords) >= 3:
            poly = Polygon(coords)
            if poly.is_valid and poly.area > 1:
                polys.append(poly)

    if not polys:
        return None
    return max(polys, key=lambda p: p.area)


def polygon_to_canvas_json(poly: Polygon):
    coords = list(poly.exterior.coords)[:-1]
    points = [{"x": float(x), "y": float(y)} for x, y in coords]
    return {
        "version": "4.4.0",
        "objects": [
            {
                "type": "polygon",
                "version": "4.4.0",
                "originX": "left",
                "originY": "top",
                "left": 0,
                "top": 0,
                "fill": "rgba(255, 0, 0, 0.2)",
                "stroke": "red",
                "strokeWidth": 2,
                "transparentCorners": False,
                "objectCaching": True,
                "points": points,
            }
        ],
    }


def extract_polygon_points_from_canvas(json_data):
    if not json_data or "objects" not in json_data:
        return None

    polys = [obj for obj in json_data["objects"] if obj.get("type") == "polygon"]
    if not polys:
        return None

    obj = polys[-1]
    pts = obj.get("points", [])
    if len(pts) < 3:
        return None

    left = float(obj.get("left", 0))
    top = float(obj.get("top", 0))
    scale_x = float(obj.get("scaleX", 1))
    scale_y = float(obj.get("scaleY", 1))

    xs, ys = [], []
    for p in pts:
        x = left + float(p["x"]) * scale_x
        y = top + float(p["y"]) * scale_y
        xs.append(x)
        ys.append(y)

    return xs, ys


def sample_random_item(pairs):
    indices_path, mask_path = random.choice(pairs)
    image, transform, crs, h, w = load_indices_rgb(indices_path, TARGET_BANDS)
    binary = load_binary_datamask(mask_path)
    comps = find_components(binary, MIN_COMPONENT_AREA)
    if not comps:
        return None

    comp = random.choice(comps)
    return {
        "indices_path": str(indices_path),
        "mask_path": str(mask_path),
        "image": image,
        "transform": transform,
        "crs": str(crs) if crs else None,
        "height": h,
        "width": w,
        "component": comp,
    }


def predict_with_sam2(model, sample):
    img = sample["image"]
    h, w = sample["height"], sample["width"]
    bbox = sample["component"]["bbox"]
    point = sample["component"]["point"]

    results = model(
        img,
        bboxes=[bbox],
        points=[point],
        labels=[1],
        verbose=False,
    )

    pred_mask = results_to_binary_mask(results, h, w)

    x1, y1, x2, y2 = bbox
    cropped = np.zeros_like(pred_mask)
    cropped[y1:y2, x1:x2] = pred_mask[y1:y2, x1:x2]

    poly = largest_polygon_from_mask(cropped)
    return cropped, poly


def make_preview(image_np, bbox=None, point=None, poly=None):
    img = Image.fromarray(image_np).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")

    if poly is not None:
        coords = list(poly.exterior.coords)
        draw.polygon(coords, outline=(255, 0, 0, 255), fill=(255, 0, 0, 50))

    if bbox is not None:
        draw.rectangle(bbox, outline=(0, 255, 0, 255), width=2)

    if point is not None:
        x, y = point
        r = 4
        draw.ellipse((x-r, y-r, x+r, y+r), fill=(0, 0, 255, 255))

    return img


def save_annotation(sample, xs, ys):
    record = {
        "image_path": sample["indices_path"],
        "mask_path": sample["mask_path"],
        "component_id": sample["component"]["component_id"],
        "bbox_xyxy": sample["component"]["bbox"],
        "prompt_point_xy": sample["component"]["point"],
        "pixel_x": [float(x) for x in xs],
        "pixel_y": [float(y) for y in ys],
        "crs": sample["crs"],
    }
    with open(OUTPUT_JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# =========================
# SESSION STATE
# =========================
pairs = discover_pairs(DATA_DIR)
if not pairs:
    st.error("No *_indices.tif / *_datamask.tif pairs found.")
    st.stop()

if "model" not in st.session_state:
    st.session_state.model = load_model()

if "sample" not in st.session_state:
    st.session_state.sample = None
    st.session_state.pred_poly = None
    st.session_state.pred_mask = None
    st.session_state.canvas_key = 0

if st.session_state.sample is None:
    sample = None
    while sample is None:
        sample = sample_random_item(pairs)
    pred_mask, pred_poly = predict_with_sam2(st.session_state.model, sample)
    st.session_state.sample = sample
    st.session_state.pred_poly = pred_poly
    st.session_state.pred_mask = pred_mask


# =========================
# SIDEBAR
# =========================
st.sidebar.header("Controls")

if st.sidebar.button("Next random sample"):
    sample = None
    while sample is None:
        sample = sample_random_item(pairs)
    pred_mask, pred_poly = predict_with_sam2(st.session_state.model, sample)
    st.session_state.sample = sample
    st.session_state.pred_poly = pred_poly
    st.session_state.pred_mask = pred_mask
    st.session_state.canvas_key += 1
    st.rerun()

show_prediction = st.sidebar.checkbox("Show SAM prediction", value=True)
show_bbox = st.sidebar.checkbox("Show bbox", value=True)
show_point = st.sidebar.checkbox("Show prompt point", value=True)

sample = st.session_state.sample
pred_poly = st.session_state.pred_poly

bbox = sample["component"]["bbox"] if show_bbox else None
point = sample["component"]["point"] if show_point else None
poly = pred_poly if show_prediction else None

st.sidebar.write("Image:", Path(sample["indices_path"]).name)
st.sidebar.write("Component:", sample["component"]["component_id"])
st.sidebar.write("Area:", sample["component"]["area"])


# =========================
# MAIN UI
# =========================
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Preview")
    preview = make_preview(sample["image"], bbox=bbox, point=point, poly=poly)
    st.image(preview, use_container_width=True)

with col2:
    st.subheader("Adjust polygon")
    st.caption("Polygon mode: click to add vertices, right-click to close polygon. Use transform mode to move/reshape.")

    initial_drawing = None
    if pred_poly is not None:
        initial_drawing = polygon_to_canvas_json(pred_poly)

    drawing_mode = st.radio(
        "Mode",
        ["transform", "polygon"],
        horizontal=True,
        index=0,
    )

    canvas_result = st_canvas(
        fill_color="rgba(255, 0, 0, 0.2)",
        stroke_width=2,
        stroke_color="red",
        background_image=preview,
        update_streamlit=True,
        height=sample["height"],
        width=sample["width"],
        drawing_mode=drawing_mode,
        initial_drawing=initial_drawing,
        display_toolbar=True,
        key=f"canvas_{st.session_state.canvas_key}",
    )

    xs_ys = extract_polygon_points_from_canvas(canvas_result.json_data)
    if xs_ys is not None:
        xs, ys = xs_ys
        st.success(f"Polygon ready: {len(xs)} vertices")
    else:
        xs, ys = None, None
        st.info("Draw or adjust a polygon, then save.")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Save annotation", type="primary", disabled=(xs is None)):
            save_annotation(sample, xs, ys)
            st.success(f"Saved to {OUTPUT_JSONL}")

    with c2:
        if st.button("Reset canvas"):
            st.session_state.canvas_key += 1
            st.rerun()

if OUTPUT_JSONL.exists():
    st.subheader("Saved labels")
    try:
        rows = []
        with open(OUTPUT_JSONL, "r", encoding="utf-8") as f:
            for line in f.readlines()[-10:]:
                rows.append(json.loads(line))
        if rows:
            df = pd.DataFrame([
                {
                    "image": Path(r["image_path"]).name,
                    "component_id": r["component_id"],
                    "n_vertices": len(r["pixel_x"]),
                }
                for r in rows
            ])
            st.dataframe(df, use_container_width=True)
    except Exception as e:
        st.warning(f"Could not preview saved labels: {e}")