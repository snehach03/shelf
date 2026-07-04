"""
Shelf Monitor Backend — FastAPI service

Wraps the trained YOLO model + zone-mapping logic (from your notebook)
into a single API endpoint: upload an image, get back per-shelf
occupancy status + an annotated image.

Run locally:
    pip install -r requirements.txt
    uvicorn main:app --reload

Then open http://127.0.0.1:8000/docs to test it interactively.
"""

from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import io
from PIL import Image

app = FastAPI(title="Shelf Monitor API")

# Allow requests from any frontend during development (tighten this before
# a real public launch — replace "*" with your actual frontend's domain).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model ONCE when the server starts, not per-request — loading a
# model on every request would be extremely slow.
MODEL_PATH = "best.pt"   # place best.pt in this same folder
model = YOLO(MODEL_PATH)

# Your manual shelf zone definitions (from the notebook).
# NOTE: these y-coordinates are calibrated for one specific camera image
# size (3264x2448 in your test images). If you use a different camera/photo
# size later, these will need recalibrating — that's expected, not a bug.
SHELVES = {
    "Shelf1": {"y_min": 0,    "y_max": 120,  "capacity": 25},
    "Shelf2": {"y_min": 450,  "y_max": 820,  "capacity": 25},
    "Shelf3": {"y_min": 820,  "y_max": 1180, "capacity": 20},
    "Shelf4": {"y_min": 1180, "y_max": 1560, "capacity": 25},
    "Shelf5": {"y_min": 1560, "y_max": 1920, "capacity": 25},
    "Shelf6": {"y_min": 1920, "y_max": 2240, "capacity": 30},
    "Shelf7": {"y_min": 2240, "y_max": 2500, "capacity": 20},
    "Shelf8": {"y_min": 2500, "y_max": 2850, "capacity": 25},
}

COLORS = {
    "FULL": (0, 200, 0),
    "LOW STOCK": (0, 255, 255),
    "ALMOST EMPTY": (0, 165, 255),
    "EMPTY": (0, 0, 255),
}


def classify_status(occupancy: float) -> str:
    """Same thresholds you used in the notebook."""
    if occupancy >= 75:
        return "FULL"
    elif occupancy >= 40:
        return "LOW STOCK"
    elif occupancy > 20:
        return "ALMOST EMPTY"
    else:
        return "EMPTY"


def analyze_shelf(img: np.ndarray):
    """
    Core logic (this is your notebook's zone-mapping, wrapped as a
    reusable function). Takes an OpenCV image (BGR numpy array),
    returns (annotated_image, results_list).
    """
    # Reset counts fresh for this image
    shelves = {name: {**info, "count": 0} for name, info in SHELVES.items()}

    results = model(img)
    boxes = results[0].boxes.xyxy

    for box in boxes:
        x1, y1, x2, y2 = box.tolist()
        center_y = (y1 + y2) / 2
        for shelf in shelves:
            if shelves[shelf]["y_min"] <= center_y <= shelves[shelf]["y_max"]:
                shelves[shelf]["count"] += 1
                break

    # Compute occupancy + status, and draw the overlay
    annotated = img.copy()
    results_list = []

    for shelf, info in shelves.items():
        occupancy = (info["count"] / info["capacity"]) * 100 if info["capacity"] else 0
        status = classify_status(occupancy)
        color = COLORS[status]

        y1, y2 = int(info["y_min"]), int(info["y_max"])

        # Left colored strip (same as your notebook version)
        cv2.rectangle(annotated, (0, y1), (40, y2), color, -1)
        text = f"{shelf} | {status} | {occupancy:.1f}%"
        cv2.putText(annotated, text, (50, y1 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        results_list.append({
            "shelf": shelf,
            "products_detected": info["count"],
            "capacity": info["capacity"],
            "occupancy_percent": round(occupancy, 2),
            "status": status,
        })

    return annotated, results_list


STATUS_BADGE_COLORS = {
    "FULL": "#1a9d4c",
    "LOW STOCK": "#d4a800",
    "ALMOST EMPTY": "#e07b00",
    "EMPTY": "#d92b2b",
}

PAGE_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Shelf Monitor</title>
    <style>
        body {{ font-family: Arial, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 20px; color: #222; }}
        h1 {{ margin-bottom: 4px; }}
        .subtitle {{ color: #666; margin-top: 0; }}
        form {{ margin: 24px 0; padding: 20px; border: 1px solid #ddd; border-radius: 8px; background: #fafafa; }}
        input[type=submit] {{ background: #222; color: white; border: none; padding: 10px 20px; border-radius: 6px; cursor: pointer; margin-left: 10px; }}
        input[type=submit]:hover {{ background: #444; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 20px; }}
        th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #eee; }}
        th {{ background: #f5f5f5; }}
        .badge {{ color: white; padding: 4px 10px; border-radius: 12px; font-size: 13px; font-weight: bold; }}
        img.result {{ max-width: 100%; border-radius: 8px; margin-top: 20px; border: 1px solid #ddd; }}
    </style>
</head>
<body>
    <h1>🛒 Shelf Monitor</h1>
    <p class="subtitle">Upload a shelf photo to check stock levels.</p>

    <form action="/analyze-html" method="post" enctype="multipart/form-data">
        <input type="file" name="file" accept="image/*" required>
        <input type="submit" value="Analyze Shelf">
    </form>

    {results_section}
</body>
</html>
"""


def render_results_html(results_list, annotated_b64):
    rows = ""
    for r in results_list:
        color = STATUS_BADGE_COLORS.get(r["status"], "#666")
        rows += f"""
        <tr>
            <td>{r['shelf']}</td>
            <td>{r['products_detected']} / {r['capacity']}</td>
            <td>{r['occupancy_percent']}%</td>
            <td><span class="badge" style="background:{color}">{r['status']}</span></td>
        </tr>"""

    return f"""
    <h2>Results</h2>
    <table>
        <tr><th>Shelf</th><th>Products (found / expected)</th><th>Occupancy</th><th>Status</th></tr>
        {rows}
    </table>
    <img class="result" src="data:image/jpeg;base64,{annotated_b64}" alt="Annotated shelf image">
    """


@app.get("/", response_class=HTMLResponse)
def root():
    """Simple upload page — no JSON, no /docs needed for normal use."""
    return PAGE_TEMPLATE.format(results_section="")


@app.post("/analyze-html", response_class=HTMLResponse)
async def analyze_html(file: UploadFile = File(...)):
    """
    Same analysis as /analyze, but returns a full HTML page with a
    readable table and the annotated image — meant for a person to look
    at directly in a browser, not for another program to parse.
    """
    contents = await file.read()
    pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    annotated, results_list = analyze_shelf(img)

    _, buffer = cv2.imencode(".jpg", annotated)
    annotated_b64 = base64.b64encode(buffer).decode("utf-8")

    results_section = render_results_html(results_list, annotated_b64)
    return PAGE_TEMPLATE.format(results_section=results_section)


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    """
    Same as /analyze-html but returns raw JSON instead of a webpage —
    this is the endpoint a frontend (like your Lovable site) will call
    programmatically, since it needs structured data, not a rendered page.
    """
    contents = await file.read()
    pil_image = Image.open(io.BytesIO(contents)).convert("RGB")
    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    annotated, results_list = analyze_shelf(img)

    _, buffer = cv2.imencode(".jpg", annotated)
    annotated_b64 = base64.b64encode(buffer).decode("utf-8")

    return JSONResponse({
        "shelves": results_list,
        "annotated_image_base64": annotated_b64,
    })
