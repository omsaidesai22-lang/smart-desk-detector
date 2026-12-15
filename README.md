# Smart Desk Item Detector & Workspace Counter (YOLOv8s + FastAPI)

Custom YOLOv8s object detection and workspace inventory web application trained to identify and count 5 non-COCO desk items:
- `highlighter` — Highlighter Pen (Stationery)
- `stapler` — Desk Stapler (Desk Hardware)
- `sticky_notes` — Sticky Notes Pad (Paper Supplies)
- `id_card` — ID Card & Lanyard (Access & Badge)
- `earbuds_case` — Wireless Earbuds Case (Personal Tech)

## Dataset & Model Development
- **Dataset Source:** Custom-collected dataset via automated image scraping (`icrawler`) supplemented with synthetic multi-item workspace collages (22 single-item images per class + 40 multi-object collages).
- **Model Architecture:** Fine-tuned **YOLOv8s** (`Ultralytics`) trained for 20 epochs at `640x640` resolution.
- **Custom Class Compliance:** Trained strictly on non-COCO desk classes rather than default pretrained labels.

## Model Evaluation Metrics
- **Precision:** <PASTE_PRECISION>
- **Recall:** <PASTE_RECALL>
- **mAP@50:** <PASTE_MAP50>
- **mAP@50-95:** <PASTE_MAP50_95>

*(Training loss and mAP curves are available in `results.png`.)*

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install fastapi uvicorn ultralytics opencv-python-headless python-multipart