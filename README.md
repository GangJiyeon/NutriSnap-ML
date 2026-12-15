# NutriSnap ML

Food detection model and inference API for **NutriSnap**, a nutrition-tracking app. Given a meal photo, it returns the detected foods with confidence scores and bounding boxes; the backend then looks up nutrition facts for each food.

This repository is the ML component of a team project (the full app lives in a private repository).

**[Live demo](https://nutrisnap.stewdiore.com)** · **[API docs](https://nutrisnap.stewdiore.com/docs)**

[![NutriSnap demo detecting beer, marshmallows, and steak with bounding boxes and confidence scores](docs/images/demo.gif)](https://nutrisnap.stewdiore.com)

Upload a food photo or try one of the three AI-generated samples. The demo shows detected foods, confidence scores, and bounding boxes. It works best with a close-up photo of one of the 38 supported foods; photos are processed in memory and are not stored by the application.

## Highlights

- **Fine-tuned YOLOv8n on 93k AI-Hub food images (38 classes)**: mAP50 **0.970**, mAP50-95 **0.887** on 11.7k held-out validation images.
- **Found, explained, and partly fixed a real-world failure mode**: the model misses foods in multi-dish table photos. Traced it to the training data, where every one of the 93k images contains a single food type. Without retraining, detecting plates and re-running the model on square crops raised the steak in a restaurant photo from **0.03 to 0.76**, and exposed the next problem: foods outside the 38 classes get confidently mislabeled.
- **PyTorch-free serving**: reimplemented YOLOv8 pre/post-processing on ONNX Runtime + NumPy/OpenCV. Docker image went from **10.2 GB to 732 MB**, memory from **478 MB to 133 MB**, and predictions are identical to Ultralytics on 200 validation images.

## My contributions

- Built the ML component end to end: data preprocessing, fine-tuning, evaluation and error analysis, ONNX serving, the FastAPI server, tests, and Docker.
- Contributed to selected backend features of the main app using Spring Boot.

## How it works

```
photo ──► FastAPI /predict ──► letterbox (OpenCV) ──► YOLOv8n (ONNX Runtime) ──► NMS + box rescale ──► [{food_name, confidence, bbox}]
                                                                                                              │
                                                                                         NutriSnap backend ◄──┘ (nutrition lookup, portion, storage)
```

## Dataset and preprocessing

**Source**: [AI-Hub food image dataset](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=242), first bundle (`음식001`). Images come with one bounding-box JSON file each. Download requires AI-Hub approval and is limited to Korean residents.

| Split | Images | Boxes | Classes |
|---|---|---|---|
| Train | 93,573 | 120,405 | 38 |
| Validation | 11,679 | 14,966 | 38 |

`src/preprocessing/json_to_yolo.py` converts the AI-Hub JSON labels into YOLO format. Several issues in the raw data showed up during conversion:

- **Validation labels cover 87 classes, but training covers only 38.** Keeping all of them would create 49 classes with zero training images and skew evaluation. The class list is therefore built from the training split only, and validation-only classes are skipped with a warning.
- **A typo in a label folder name**: `닭파프라카볶음` in the labels vs. `닭파프리카볶음` in the images. Because of the mismatch, the whole class silently dropped out until the label folder was renamed to match.
- **Minor noise**: 33 validation labels point to image files that do not exist, and 2 boxes fall slightly outside the image. These are skipped.

## Training

| Setting | Value |
|---|---|
| Base model | YOLOv8n (COCO pretrained), 3.1M parameters |
| Image size / epochs | 640 / 100 (early-stopping patience 20) |
| Batch size | 27 (auto-selected for 8 GB VRAM) |
| Hardware / time | RTX 3050 8 GB, ~22 hours |

![Training and validation loss, validation mAP over 100 epochs](docs/images/training_curves.png)

Validation loss keeps falling alongside training loss through all 100 epochs, so there is no sign of overfitting. Validation loss sits below training loss because training images go through heavy augmentation (mosaic, color jitter) and validation images do not. The step at epoch 91 is where mosaic augmentation switches off for the last 10 epochs (`close_mosaic=10`). mAP was still rising at epoch 100, so a longer run would likely gain a little more.

## Results

Validation set (11,679 images):

| Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|
| 0.945 | 0.951 | **0.970** | **0.887** |

Out of 38 classes, 22 reach mAP50 ≥ 0.99 and 32 reach ≥ 0.95.

![Per-class validation mAP50 and mAP50-95, sorted](docs/images/per_class_map.png)

The weakest classes:

| Class | Val images | mAP50 | mAP50-95 | Note |
|---|---|---|---|---|
| 돼지감자 (Jerusalem artichoke) | 29 | 0.787 | 0.635 | very few validation images, so the score is noisy |
| 모짜렐라치즈 (mozzarella) | 34 | 0.790 | 0.581 | recall 0.69; often appears as small pieces on top of other dishes |
| 모듬초밥 (assorted sushi) | 92 | 0.863 | 0.748 | |

Inference on the trained model (RTX 3050) takes about 2 ms per image. Per-class numbers are in [`docs/per_class_metrics.csv`](docs/per_class_metrics.csv), and both charts are generated by `scripts/plot_results.py`.

## Limitations: wide shots of multiple plates

The validation score is measured on images from the same AI-Hub distribution as the training data. Testing on real-world photos showed a clear gap:

- On a restaurant photo with six or seven dishes on the table, the model found nothing. The steak on the table scored **0.01** confidence.
- Cropping only the steak plate out of the same photo raised it to **0.62**, and a separate photo of a single steak plate scored **0.93**, so the model does recognize steak.

Analyzing the training labels explains the gap:

| Training label statistic | Value |
|---|---|
| Food types per image | **1 in 100% of images** |
| Boxes per image | 1 box: 81%, 2: 9%, 3: 10% (same food repeated, e.g. several macarons) |
| Median box area | 27% of the image |

The training images contain only one food type each, usually large and centered. The observed failure concerns wide table photos with several plates, where each food occupies a small part of the image. This does not mean that different foods on a single plate cannot be detected together, although performance on mixed plates has not been systematically evaluated.

### Plate detection and cropping

Since the model does recognize steak when it fills the frame, the fix was to make each dish fill the frame, without retraining:

```
photo ─┬─► food model (full image) ───────────────────────────────┐
       └─► plate detector ─► square crop per plate ─► food model ─┴─► merge (NMS) ─► results
```

- **Plate detector**: [YOLO-World](https://docs.ultralytics.com/models/yolo-world/) (`yolov8s-worldv2`), an open-vocabulary detector, with its classes fixed to `plate, bowl, dish, tray, cutting board` (COCO has `bowl` but no `plate`). Exported this way, its ONNX output has the same format as YOLOv8, so the server reuses the same pre/post-processing code and still needs no PyTorch.
- `wine glass, glass, cup` are detected too and then dropped. Without them, wine glasses were detected as bowls and the crops came back as "pu-erh tea".
- Crops run only when at least two plates are found, so close-up photos keep their original result.
- **Crops must be square.** Cropping the steak plate to its wide bounding box scored 0.32 (0.23 with a 10% margin), while a square crop around the same plate scored 0.78. A wide crop is letterboxed with large gray bars, which looks nothing like the square close-ups the model was trained on.

| Photo | Before | After |
|---|---|---|
| Restaurant table, 7 dishes | nothing found | steak **0.76**; ribs → "steak" 0.89; cream soup → "miso soup" 0.88; pasta → "rolled omelette" 0.67 |
| Restaurant table, 5 dishes | nothing found | steak **0.68**; ribs → "steak" 0.40 |
| Two steak close-ups | 0.70 / 0.93 | unchanged |

**Foods outside the 38 classes are confidently mislabeled.** The model was only ever asked "which of these 38 is it?", and the only negatives it saw were AI-Hub backgrounds, never a food outside the list. Before cropping, this was hidden because nothing was detected. Score thresholds cannot separate these errors (pasta was labeled "rolled omelette" at 0.91 in one run), so every detection that comes from a crop is returned with `"needs_review": true`.

Cost, measured with ONNX Runtime on one thread to approximate the server's CPU limit: latency rises from about 80 ms to 350–500 ms on close-ups and about 1 s on a 7-plate photo, and the plate model adds 50 MB. Crop settings were chosen by looking at four photos, so the numbers above are examples, not an evaluation; a labeled set of real table photos is still needed.

**Decision: plate cropping is off by default, including in the live demo.** It turns "nothing found" into "something found, sometimes confidently wrong", and it slows down every photo, including the close-ups that most users upload. It can be enabled with `plate_model_path` in `config.yaml` (with `max_detections` raised, since multi-dish photos return more foods). It should stay off until an evaluation on real table photos shows a net gain. The full decision log is in [`docs/multi_plate.md`](docs/multi_plate.md).

## Serving with ONNX Runtime

The original server loaded the `.pt` model through Ultralytics, which pulls in PyTorch, including CUDA libraries even on CPU-only servers. The server now runs the exported ONNX model directly:

- `src/inference/predict.py` reimplements letterbox resizing, class-wise NMS, and rescaling of boxes back to the original image with NumPy/OpenCV. Class names are read from the ONNX model metadata.
- `requirements.txt` (server) and `requirements-train.txt` (training/export) are split, so the Docker image installs only the server dependencies.

| | PyTorch + Ultralytics (before) | **ONNX Runtime (after)** |
|---|---|---|
| Docker image size | 10.2 GB | **732 MB** |
| Image build time | 8 min 6 s | **43 s** |
| Container memory after first request | 478 MB | **133 MB** |
| First request latency (single run) | 944 ms | **181 ms** |

**Parity check**: on 200 validation images, the new pipeline and Ultralytics (running the same ONNX model) return the same number of boxes on every image and the same class for all 266 boxes, with 0.0 confidence difference and a mean box IoU of 0.999.

One lesson from this step: the first version resized images with PIL instead of OpenCV, and confidence scores drifted by up to 0.25. Matching the training-time preprocessing (OpenCV `INTER_LINEAR`) made the outputs identical.

## API

### `POST /predict`

```bash
curl -X POST "http://localhost:8000/predict" -F "image=@sample.jpg"
```

```json
{
  "detections": [
    {"food_name": "마카롱", "confidence": 0.94, "bbox": [140, 2, 526, 774]},
    {"food_name": "마카롱", "confidence": 0.91, "bbox": [584, 532, 964, 777]}
  ]
}
```

- `bbox` is `[x1, y1, x2, y2]` in original image pixels.
- Detections below `confidence_threshold`, and all detections found in plate crops, are returned with `"needs_review": true`, so the app can ask the user to confirm them.
- Non-image uploads return `400`.

### `GET /health`

Returns `{"status": "ok"}`.

### Configuration (`config.yaml`)

```yaml
confidence_threshold: 0.7   # below this, detections are flagged needs_review
max_detections: 5           # maximum foods returned per image
model_path: "models/food_yolov8.onnx"
# plate_model_path: "models/plate_yoloworld.onnx" # optional plate cropping, off by default (see Limitations)
```

## Getting started

### Run the inference server (Docker)

Place the trained `models/food_yolov8.onnx` and `models/plate_yoloworld.onnx` first (model weights are not tracked in git).

```bash
docker build -t nutrisnap-ml .
docker run -p 8000:8000 nutrisnap-ml
```

### Live deployment

The demo runs on a **Vultr VM in Seoul** (Ubuntu 24.04, 1 vCPU, 2 GB RAM), using Docker and CPU-only ONNX Runtime inference. Cloudflare Tunnel connects the public HTTPS hostname to the API container over a shared Docker network; the API port is not published on the host.

```text
https://nutrisnap.stewdiore.com → Cloudflare Tunnel → FastAPI container :8000 → ONNX model
```

The container restarts automatically unless explicitly stopped, and has a 512 MiB memory limit, a 0.75 CPU limit, and a `/health` check. After a sample inference, container memory usage was approximately **128 MiB**. The health endpoint, demo page, model class list, and inference on all three sample photos were verified after deployment.

### Automatic deployment

GitHub Actions runs the test suite on pull requests and pushes to `main`. After tests pass on `main`, it uploads the application source over SSH, builds a Docker image on the server, and restarts the API. The trained model stays on the server at `/opt/nutrisnap-ml/models/food_yolov8.onnx` and is not stored in GitHub. Model loading and a steak sample prediction are checked after deployment; a failed container or inference check triggers a rollback to the previous image.

The workflow uses repository Actions secrets `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_SSH_KEY`, and `DEPLOY_KNOWN_HOSTS`. Deployment files are in `deploy/`; progress and errors appear in the repository's **Actions** tab. The workflow can also be run manually on `main` using **Run workflow**.

### Local setup

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# inference server only
pip install -r requirements.txt

# training + ONNX export (install the CUDA build of torch first for GPU training)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-train.txt
```

### Train and export

```bash
# 1. Convert AI-Hub labels to YOLO format.
#    Expects data/raw/{training,validation}/ with one folder whose name contains "라벨" (labels) and one containing "원천" (images).
#    Use --copy on Windows (symlinks need admin rights).
python src/preprocessing/json_to_yolo.py --input data/raw/ --output data/processed/ --copy

# 2. Fine-tune (best weights are copied to models/food_yolov8.pt)
python src/training/train.py --epochs 100
python src/training/train.py --resume        # continue an interrupted run

# 3. Export to ONNX for serving (food model, then the YOLO-World plate detector)
python src/inference/export_onnx.py
python -m src.inference.export_plate_detector

# 4. Run the server and tests
uvicorn src.api.main:app --port 8000
pytest
```

AI-Hub zip files store Korean file names in CP949. Some unzip tools garble them, so extract with a tool that supports CP949, for example Python's `zipfile.ZipFile(path, metadata_encoding="cp949")`.

## Project structure

```
├── src/
│   ├── preprocessing/json_to_yolo.py   # AI-Hub JSON -> YOLO labels
│   ├── training/train.py               # YOLOv8 fine-tuning (+ --resume)
│   ├── inference/
│   │   ├── predict.py                  # ONNX Runtime inference, pre/post-processing, plate crops
│   │   ├── export_onnx.py              # .pt -> .onnx
│   │   └── export_plate_detector.py    # YOLO-World plate detector -> .onnx
│   └── api/main.py                     # FastAPI app (/predict, /health)
├── tests/
│   ├── test_api.py                     # API schema and error handling
│   └── test_postprocess.py             # letterbox, NMS, box rescaling, plate crops
├── config.yaml
├── Dockerfile
├── requirements.txt                    # server (ONNX Runtime, no PyTorch)
└── requirements-train.txt              # training / export (Ultralytics, PyTorch)
```

`data/`, `models/`, and `runs/` are not tracked in git.

## Scope

This service only answers "which foods are in this photo, and where". The NutriSnap backend handles the rest:

- **Nutrition lookup**: after the food name is confirmed, it is looked up in the nutrition table (Supabase).
- **Portion size**: currently set manually in the app (default 1 serving). Volume estimation with depth models is a separate research track.
- **Storage and auth**: Supabase.

## Data source and attribution

This project uses the **"건강관리를 위한 음식 이미지" (Food Images for Health Care)** dataset from [AI-Hub](https://www.aihub.or.kr), built with support from the National Information Society Agency (NIA, 한국지능정보사회진흥원) of Korea. The dataset itself is not redistributed in this repository or in the demo.

> 이 결과물은 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의 지원을 받아 구축된 "건강관리를 위한 음식 이미지" 데이터를 활용하였습니다. (AI-Hub, www.aihub.or.kr)

The sample photos in the demo are AI-generated and are not part of the AI-Hub dataset.

## Timeline

- **Jul 10 – Aug 30, 2026**: inference API skeleton, preprocessing, training and export scripts, API tests and Docker
- **Oct 26 – Oct 31, 2026**: full training run on 93k images, error analysis, ONNX Runtime serving, documentation
- **Nov 1, 2026**: deployed the public demo on Vultr with Docker and Cloudflare Tunnel; verified sample inference through the public domain
- **Dec 15, 2026**: plate detection and square cropping for multi-dish photos (experiment, off by default)
