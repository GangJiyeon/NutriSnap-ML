# NutriSnap ML: Food Detection Training and Serving

[한국어](README.md) | **English**
[![CI](https://github.com/GangJiyeon/NutriSnap-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/GangJiyeon/NutriSnap-ML/actions/workflows/ci.yml)

An inference API that serves a YOLOv8n model, fine-tuned on 93k AI-Hub food images, with ONNX Runtime and no PyTorch. I wrote the preprocessing and NMS, compared the results with the original pipeline, and set up automatic deployment to a 1 vCPU server with GitHub Actions. This is the ML part of NutriSnap, a two-person team project.

[Demo](https://nutrisnap.stewdiore.com) · [API docs](https://nutrisnap.stewdiore.com/docs) · [Backend code](https://github.com/GangJiyeon/nutrisnap-backend)

```
Training    AI-Hub JSON → YOLO labels → YOLOv8n fine-tuning → ONNX export
Inference   photo → letterbox (OpenCV) → ONNX Runtime → NMS, box rescaling → JSON
Deployment  push to main → tests → image build → sample inference check → live (previous image restored on failure)
```

![Demo](docs/images/demo.gif)

## Results

### Serving

| | PyTorch + Ultralytics | ONNX Runtime (final) |
|---|---|---|
| Docker image | 10.2 GB | **732 MB** |
| Memory after first request | 478 MB | **133 MB** |
| Image build | 486 s | **43 s** |
| First request (single run) | 944 ms | **181 ms** |

- On 200 validation images, the class and confidence of all 266 boxes matched. (mean IoU 0.999)
- The first version resized images with PIL, and confidence differed by up to 0.25. Switching to OpenCV `INTER_LINEAR`, as used in training, fixed it.

### Model

| Validation images | Classes | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| 11,679 | 38 | 0.945 | 0.951 | **0.970** | **0.887** |

- 22 of 38 classes reach mAP50 0.99 or higher, and 32 reach 0.95 or higher.
- The weakest classes are Jerusalem artichoke (0.787) and mozzarella (0.790), with only 29 and 34 validation images. ([per-class metrics](docs/per_class_metrics.csv))
- These scores are for the AI-Hub validation set. The model does not perform this well on real table photos with several plates.

![Training curves](docs/images/training_curves.png)

### Experiment: photos with several plates

The model found no food in restaurant photos, so I looked for the cause. Every training image contained only one type of food. Instead of retraining, I detected plates first (YOLO-World), cropped each one, and ran the model again.

| Input | Steak confidence |
|---|---|
| Full table photo | 0.01–0.03 |
| Cropped to the plate's shape | 0.32 |
| Square crop | **0.78** |

A square crop looks more like the training images, so confidence rose. However, pasta, which is not one of the 38 classes, was labeled as rolled omelet (0.91), and response time grew from about 80 ms to 350–1,000 ms. The crop scores come from a second restaurant photo. I checked this on only four photos, so it is off by default. ([experiment notes, in Korean](docs/multi_plate.md))

## Method

| Step | Details |
|---|---|
| Data | Converted 93,573 training and 11,679 validation images to YOLO format. Excluded 49 validation classes missing from training, recovered a class lost to a folder-name typo, and skipped 33 labels with no image ([json_to_yolo.py](src/preprocessing/json_to_yolo.py)) |
| Training | YOLOv8n, 640 px, 100 epochs, about 22 hours on an RTX 3050. Interrupted training can be resumed ([train.py](src/training/train.py)) |
| Inference | Letterbox, class-wise NMS, and box rescaling written with NumPy and OpenCV. Corrects EXIF rotation in phone photos ([predict.py](src/inference/predict.py)) |
| Nutrition data | Filtered outliers from a public Korean food nutrition database, picked one representative value per food, and exported a CSV for the app database ([build_nutrition_csv.py](scripts/build_nutrition_csv.py)) |
| API | `/predict`, `/classes`, `/health`. Results below 0.7 confidence are marked `needs_review`; files over 10 MB return 413 and non-images return 400 ([main.py](src/api/main.py)) |
| Tests | 18 tests for API responses, error handling, letterbox, NMS, box rescaling, and plate crops ([tests/](tests)) |
| Deployment | Tests run on pull requests and pushes to `main`, and `main` deploys only if they pass. Images are tagged by commit SHA; a deploy checks that 38 classes load and a sample food is detected, restores the previous image on failure, and blocks simultaneous deployments ([ci.yml](.github/workflows/ci.yml) · [deploy.sh](deploy/deploy.sh)) |
| Operations | VM with 1 vCPU and 2 GB RAM, 512 MB container memory limit, API port kept private with Cloudflare Tunnel. The SSH key can run only the deploy command ([compose.yaml](deploy/compose.yaml) · [receive.sh](deploy/receive.sh)) |

## API example

```bash
curl -X POST https://nutrisnap.stewdiore.com/predict -F "image=@sample.jpg"
```

```json
{"detections": [{"food_name": "마카롱", "confidence": 0.94, "bbox": [140, 2, 526, 774]}]}
```

`bbox` is `[x1, y1, x2, y2]` in pixels of the original image. Food names are in Korean.

## Run

```bash
git clone https://github.com/GangJiyeon/NutriSnap-ML.git
cd NutriSnap-ML
pip install -r requirements.txt

python -m pytest                     # runs without the model file
uvicorn src.api.main:app --port 8000 # needs models/food_yolov8.onnx
```

The model file and training data are not in this repository. To train the model, put the AI-Hub data in `data/raw/` and run:

```bash
pip install -r requirements-train.txt
python src/preprocessing/json_to_yolo.py --input data/raw/ --output data/processed/ --copy
python src/training/train.py --epochs 100
python src/inference/export_onnx.py
```

## Limitations

- Foods outside the 38 classes may be labelled as similar ones.
- There is no separate evaluation set of real photos.
- There is only one server, so each deployment causes a short interruption. Model files are copied by hand.

## Data source

This project uses the "건강관리를 위한 음식 이미지" (Food Images for Health Care) dataset from [AI-Hub](https://www.aihub.or.kr), built with support from the National Information Society Agency (NIA) and funding from the Ministry of Science and ICT of Korea.

## References

- Ultralytics YOLOv8: [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- Cheng, T. et al. (2024). YOLO-World: Real-Time Open-Vocabulary Object Detection. *CVPR 2024*. [arXiv:2401.17270](https://arxiv.org/abs/2401.17270) (used in the multi-plate experiment)
