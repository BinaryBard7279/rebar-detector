import base64
from io import BytesIO
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps
import uvicorn

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "weights" / "best.onnx"

# ГОСТ 34028-2016
GOST_WEIGHT_KG_PER_METER = {
    6: 0.222, 8: 0.395, 10: 0.617, 12: 0.888,
    14: 1.208, 16: 1.578, 18: 1.998, 20: 2.466,
    22: 2.984, 25: 3.853, 28: 4.834, 32: 6.313,
}

session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
input_size = int(session.get_inputs()[0].shape[2])

app = FastAPI(title="Детектирование и учёт арматуры по ГОСТ 34028-2016", docs_url=None)
app.mount("/swagger", StaticFiles(directory=APP_DIR / "templates" / "swagger"), name="swagger")


def make_input(photo):
    image_width, image_height = photo.size
    ratio = min(input_size / image_width, input_size / image_height)
    scaled_width = int(round(image_width * ratio))
    scaled_height = int(round(image_height * ratio))
    resized = photo.resize((scaled_width, scaled_height), Image.Resampling.BILINEAR)

    canvas = Image.new("RGB", (input_size, input_size), (114, 114, 114))
    pad_x = (input_size - scaled_width) // 2
    pad_y = (input_size - scaled_height) // 2
    canvas.paste(resized, (pad_x, pad_y))

    tensor = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))
    return np.expand_dims(tensor, axis=0), ratio, pad_x, pad_y


def nms(boxes, scores, iou_limit=0.45):
    keep = []
    order = scores.argsort()[::-1]
    while len(order) > 0:
        best = int(order[0])
        keep.append(best)
        if len(order) == 1:
            break
        rest = order[1:]
        inter_x1 = np.maximum(boxes[best, 0], boxes[rest, 0])
        inter_y1 = np.maximum(boxes[best, 1], boxes[rest, 1])
        inter_x2 = np.minimum(boxes[best, 2], boxes[rest, 2])
        inter_y2 = np.minimum(boxes[best, 3], boxes[rest, 3])
        inter_area = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(0.0, inter_y2 - inter_y1)
        area_best = (boxes[best, 2] - boxes[best, 0]) * (boxes[best, 3] - boxes[best, 1])
        area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter_area / (area_best + area_rest - inter_area + 1e-6)
        order = rest[iou <= iou_limit]
    return keep


def run_model(photo, threshold):
    tensor, ratio, pad_x, pad_y = make_input(photo)
    output = session.run(None, {input_name: tensor})[0][0].T

    scores = output[:, 4:].max(axis=1)
    good = scores >= threshold
    if not np.any(good):
        return []

    output = output[good]
    scores = scores[good]

    center_x, center_y, box_w, box_h = output[:, 0], output[:, 1], output[:, 2], output[:, 3]
    x1 = (center_x - box_w / 2.0 - pad_x) / ratio
    y1 = (center_y - box_h / 2.0 - pad_y) / ratio
    x2 = (center_x + box_w / 2.0 - pad_x) / ratio
    y2 = (center_y + box_h / 2.0 - pad_y) / ratio
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    image_width, image_height = photo.size
    found = []
    for index in nms(boxes, scores):
        bx1 = max(0, min(image_width, int(round(float(boxes[index, 0])))))
        by1 = max(0, min(image_height, int(round(float(boxes[index, 1])))))
        bx2 = max(0, min(image_width, int(round(float(boxes[index, 2])))))
        by2 = max(0, min(image_height, int(round(float(boxes[index, 3])))))
        if bx2 > bx1 and by2 > by1:
            found.append((bx1, by1, bx2, by2, round(float(scores[index]), 3)))
    return found


@app.get("/")
def index():
    return FileResponse(APP_DIR / "templates" / "index.html")


@app.get("/docs", include_in_schema=False)
def docs():
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title=f"{app.title} — API",
        swagger_js_url="/swagger/swagger-ui-bundle.js",
        swagger_css_url="/swagger/swagger-ui.css",
    )


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    confidence: float = Query(0.40, ge=0.05, le=0.95),
    mm_per_px: float = Query(0.0, ge=0.0, le=50.0),
    rod_length_m: float = Query(11.7, gt=0.1, le=24.0),
):
    content = await file.read()
    try:
        with Image.open(BytesIO(content), formats=("JPEG", "PNG", "WEBP")) as img:
            photo = ImageOps.exif_transpose(img).convert("RGB")
    except Exception:
        raise HTTPException(400, "Нужно фото в формате JPG, PNG или WEBP")

    image_width, image_height = photo.size
    found = run_model(photo, confidence)

    result_image = photo.copy()
    draw = ImageDraw.Draw(result_image)
    line_width = max(2, min(image_width, image_height) // 350)

    detections = []
    for item_id, (x1, y1, x2, y2, score) in enumerate(found, start=1):
        width_px = x2 - x1
        height_px = y2 - y1
        diameter_px = round((width_px + height_px) / 2.0, 1)
        detections.append({
            "id": item_id,
            "bbox": [x1, y1, x2, y2],
            "confidence": score,
            "width_px": width_px,
            "height_px": height_px,
            "diameter_px": diameter_px,
        })
        draw.rectangle([x1, y1, x2, y2], outline=(220, 38, 38), width=line_width)
        center_x, center_y = (x1 + x2) // 2, (y1 + y2) // 2
        dot = max(3, line_width + 1)
        draw.ellipse([center_x - dot, center_y - dot, center_x + dot, center_y + dot], fill=(34, 197, 94))

    avg_width = round(float(np.mean([d["width_px"] for d in detections])), 1) if detections else 0.0
    avg_height = round(float(np.mean([d["height_px"] for d in detections])), 1) if detections else 0.0
    avg_diameter = round(float(np.mean([d["diameter_px"] for d in detections])), 1) if detections else 0.0

    gost_calc = None
    if detections and mm_per_px > 0:
        avg_diameter_mm = round(avg_diameter * mm_per_px, 2)
        gost_diameter = min(GOST_WEIGHT_KG_PER_METER, key=lambda d: abs(d - avg_diameter_mm))
        kg_per_m = GOST_WEIGHT_KG_PER_METER[gost_diameter]
        total_length = round(len(detections) * rod_length_m, 2)
        total_weight_kg = round(total_length * kg_per_m, 1)
        gost_calc = {
            "avg_diameter_mm": avg_diameter_mm,
            "gost_diameter_mm": gost_diameter,
            "kg_per_m": kg_per_m,
            "rod_length_m": rod_length_m,
            "total_length_m": total_length,
            "total_weight_kg": total_weight_kg,
            "total_weight_tons": round(total_weight_kg / 1000.0, 3),
        }

    buffer = BytesIO()
    result_image.save(buffer, format="JPEG", quality=88)

    return {
        "found": len(detections),
        "image_size": {"width": image_width, "height": image_height},
        "avg_width_px": avg_width,
        "avg_height_px": avg_height,
        "avg_diameter_px": avg_diameter,
        "gost_calc": gost_calc,
        "detections": detections,
        "image": base64.b64encode(buffer.getvalue()).decode("ascii"),
    }


if __name__ == "__main__":
    port = int(os.getenv("PORT", "8000"))
    print(f"Сервер запущен: http://127.0.0.1:{port}")
    uvicorn.run(app, host="0.0.0.0", port=port)
