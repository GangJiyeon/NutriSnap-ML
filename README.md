# NutriSnap ML: 음식 탐지 모델 학습·서빙

**한국어** | [English](README.en.md)
[![CI](https://github.com/GangJiyeon/NutriSnap-ML/actions/workflows/ci.yml/badge.svg)](https://github.com/GangJiyeon/NutriSnap-ML/actions/workflows/ci.yml)

AI-Hub 음식 이미지 9.3만 장으로 YOLOv8n을 파인튜닝하고, PyTorch 없이 ONNX Runtime으로 서빙하는 추론 API입니다. 전처리와 NMS를 직접 구현해 기존 파이프라인과 결과를 비교했고, GitHub Actions로 1 vCPU 서버에 자동 배포합니다. 2인 팀 프로젝트 NutriSnap의 ML 파트입니다.

[데모](https://nutrisnap.stewdiore.com) · [API 문서](https://nutrisnap.stewdiore.com/docs) · [백엔드 코드](https://github.com/GangJiyeon/nutrisnap-backend)

```
학습  AI-Hub JSON → YOLO 라벨 변환 → YOLOv8n 파인튜닝 → ONNX 변환
추론  사진 → letterbox(OpenCV) → ONNX Runtime → NMS·좌표 복원 → JSON
배포  main push → 테스트 → 이미지 빌드 → 샘플 추론 확인 → 반영 (실패 시 이전 이미지로 복구)
```

![데모](docs/images/demo.gif)

## 결과

### 서빙

| | PyTorch + Ultralytics | ONNX Runtime (최종) |
|---|---|---|
| Docker 이미지 | 10.2GB | **732MB** |
| 첫 요청 후 메모리 | 478MB | **133MB** |
| 이미지 빌드 | 486초 | **43초** |
| 첫 요청 응답 시간 (1회 측정) | 944ms | **181ms** |

- 검증 이미지 200장에서 박스 266개의 클래스와 신뢰도가 모두 일치했습니다. (평균 IoU 0.999)
- 초기에는 PIL 리사이즈로 인해 신뢰도가 최대 0.25 차이 났으며, 학습 시와 동일한 OpenCV `INTER_LINEAR`를 적용해 해결했습니다.

### 모델

| 검증 이미지 | 클래스 | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| 11,679장 | 38 | 0.945 | 0.951 | **0.970** | **0.887** |

- 38종 중 22종이 mAP50 0.99 이상, 32종이 0.95 이상입니다.
- 가장 약한 클래스는 돼지감자(0.787)와 모짜렐라치즈(0.790)입니다. 검증 이미지가 각각 29장, 34장뿐입니다. ([클래스별 지표](docs/per_class_metrics.csv))
- AI-Hub 검증셋 기준입니다. 접시가 여러 개인 실제 식탁 사진에서는 이 성능이 나오지 않습니다.

![학습 곡선](docs/images/training_curves.png)

### 여러 접시 사진 개선 실험

식당 사진에서 음식을 찾지 못해 원인을 분석했습니다. 학습 이미지에는 모두 음식이 한 종류씩만 있었습니다. 재학습 대신 YOLO-World로 접시를 먼저 검출하고, 접시별로 크롭해 다시 추론했습니다.

| 입력 | 스테이크 신뢰도 |
|---|---|
| 식탁 전체 사진 | 0.01~0.03 |
| 접시 윤곽 기준 크롭 | 0.32 |
| 정사각형 크롭 | **0.78** |

크롭 결과는 다른 식당 사진에서 측정했습니다. 정사각형으로 크롭하면 학습 이미지와 구도가 비슷해져 신뢰도가 상승했습니다. 하지만 38종에 없는 파스타를 달걀말이(0.91)로 잘못 분류했고, 응답 시간도 약 80ms에서 350~1,000ms로 늘었습니다. 사진 4장으로만 확인한 결과이므로 기본 설정에서는 비활성화했습니다. ([실험 기록](docs/multi_plate.md))

## 방법

| 단계 | 내용 |
|---|---|
| 데이터 | 학습 93,573장·검증 11,679장을 YOLO 형식으로 변환. 학습에 없는 검증 클래스 49종 제외, 폴더명 오타로 누락된 클래스 복구, 이미지가 없는 라벨 33개 제외 ([json_to_yolo.py](src/preprocessing/json_to_yolo.py)) |
| 학습 | YOLOv8n, 640px, 100 epoch, RTX 3050에서 약 22시간. 중단된 학습 이어하기 지원 ([train.py](src/training/train.py)) |
| 추론 | letterbox, 클래스별 NMS, 좌표 복원을 NumPy·OpenCV로 구현. 휴대폰 사진의 EXIF 회전 보정 ([predict.py](src/inference/predict.py)) |
| 영양 데이터 | 통합 식품영양성분DB에서 이상치를 제거하고 음식별 대푯값을 산출해 DB 적재용 CSV로 변환 ([build_nutrition_csv.py](scripts/build_nutrition_csv.py)) |
| API | `/predict`, `/classes`, `/health`. 신뢰도 0.7 미만은 `needs_review` 표시, 10MB 초과는 413, 이미지가 아니면 400 ([main.py](src/api/main.py)) |
| 테스트 | 18개. API 응답과 오류 처리, letterbox, NMS, 좌표 복원, 접시 크롭 ([tests/](tests)) |
| 배포 | PR·`main` 푸시마다 테스트, 통과해야 배포. 커밋 SHA로 이미지 태그, 클래스 38개 로드와 샘플 탐지를 확인하고 반영. 실패 시 이전 이미지로 복구, 동시 배포 방지 ([ci.yml](.github/workflows/ci.yml) · [deploy.sh](deploy/deploy.sh)) |
| 운영 | 1 vCPU·2GB VM, 메모리 512MB 제한, Cloudflare Tunnel로 API 포트 비공개. SSH 키로는 배포 명령만 실행 ([compose.yaml](deploy/compose.yaml) · [receive.sh](deploy/receive.sh)) |

## API 예시

```bash
curl -X POST https://nutrisnap.stewdiore.com/predict -F "image=@sample.jpg"
```

```json
{"detections": [{"food_name": "마카롱", "confidence": 0.94, "bbox": [140, 2, 526, 774]}]}
```

`bbox`는 원본 이미지 기준 `[x1, y1, x2, y2]` 픽셀 좌표입니다.

## 실행

```bash
git clone https://github.com/GangJiyeon/NutriSnap-ML.git
cd NutriSnap-ML
pip install -r requirements.txt

python -m pytest                     # 모델 파일 없이 실행 가능
uvicorn src.api.main:app --port 8000 # models/food_yolov8.onnx 필요
```

모델 파일과 학습 데이터는 저장소에 없습니다. 직접 학습하려면 AI-Hub 데이터를 `data/raw/`에 두고 실행합니다.

```bash
pip install -r requirements-train.txt
python src/preprocessing/json_to_yolo.py --input data/raw/ --output data/processed/ --copy
python src/training/train.py --epochs 100
python src/inference/export_onnx.py
```

## 한계

- 38종에 없는 음식은 비슷한 음식으로 잘못 분류할 수 있습니다.
- 실제 사진으로 만든 별도 평가셋이 없습니다.
- 단일 서버 구성이라 배포 시 짧은 서비스 중단이 발생하며, 모델 파일은 수동으로 배포합니다.

## 데이터 출처

이 결과물은 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의 지원을 받아 구축된 "건강관리를 위한 음식 이미지" 데이터를 활용하였습니다. (AI-Hub, www.aihub.or.kr)

## 참고

- Ultralytics YOLOv8: [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)
- Cheng, T. et al. (2024). YOLO-World: Real-Time Open-Vocabulary Object Detection. *CVPR 2024*. [arXiv:2401.17270](https://arxiv.org/abs/2401.17270) (여러 접시 사진 실험에 사용)
