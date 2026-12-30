# NutriSnap ML: Food Detection Training and Serving

[한국어](README.md) | **English**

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

- On 200 validation images, the class and confidence of all 266 boxes matched. (mean IoU 0.999)
- The first version resized images with PIL, and confidence differed by up to 0.25. Switching to OpenCV `INTER_LINEAR`, as used in training, fixed it.

### Model

| Validation images | Classes | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| 11,679 | 38 | 0.945 | 0.951 | **0.970** | **0.887** |

These scores are for the AI-Hub validation set. The model does not perform this well on real table photos with several plates.

## Method

| Step | Details |
|---|---|
| Data | Excluded 49 validation classes missing from training, and recovered a class lost to a folder-name typo ([json_to_yolo.py](src/preprocessing/json_to_yolo.py)) |
| Training | YOLOv8n, 640 px, 100 epochs, about 22 hours on an RTX 3050 ([train.py](src/training/train.py)) |
| Inference | Letterbox, class-wise NMS, and box rescaling written with NumPy and OpenCV ([predict.py](src/inference/predict.py)) |
| API | Results below 0.7 confidence are marked `needs_review`; uploads are limited to 10 MB ([main.py](src/api/main.py)) |
| Deployment | Images tagged by commit SHA; goes live after 38 classes load and a sample food is detected ([deploy.sh](deploy/deploy.sh)) |
| Operations | VM with 1 vCPU and 2 GB RAM, 512 MB container memory limit, API port kept private with Cloudflare Tunnel ([compose.yaml](deploy/compose.yaml)) |

## Run

```bash
git clone https://github.com/GangJiyeon/NutriSnap-ML.git
cd NutriSnap-ML
pip install -r requirements.txt

python -m pytest                     # runs without the model file
uvicorn src.api.main:app --port 8000 # needs models/food_yolov8.onnx
```

The model file and training data are not in this repository.

## Limitations

- The model often misses foods in photos with several plates. Every training image contained only one type of food.
- Running the model on each plate separately raised the confidence for steak from 0.01–0.03 to 0.76. It also mislabeled foods outside the 38 classes, so this is off by default. ([experiment notes, in Korean](docs/multi_plate.md))
- There is no separate evaluation set of real photos.
- There is only one server, so each deployment causes a short interruption. Model files are copied by hand.

## Data source

This project uses the "건강관리를 위한 음식 이미지" (Food Images for Health Care) dataset from [AI-Hub](https://www.aihub.or.kr), built with support from the National Information Society Agency (NIA) and funding from the Ministry of Science and ICT of Korea.
