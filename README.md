# NutriSnap ML: 음식 탐지 모델 학습·서빙

**한국어** | [English](README.en.md)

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

- 검증 이미지 200장에서 박스 266개의 클래스와 신뢰도가 모두 일치했습니다. (평균 IoU 0.999)
- 처음에는 PIL로 리사이즈해 신뢰도가 최대 0.25 달랐고, 학습과 같은 OpenCV `INTER_LINEAR`로 바꿔 맞췄습니다.

### 모델

| 검증 이미지 | 클래스 | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| 11,679장 | 38 | 0.945 | 0.951 | **0.970** | **0.887** |

AI-Hub 검증셋 기준입니다. 접시가 여러 개인 실제 식탁 사진에서는 이 성능이 나오지 않습니다.

## 방법

| 단계 | 내용 |
|---|---|
| 데이터 | 학습에 없는 검증 클래스 49종 제외, 폴더명 오타로 빠진 클래스 복구 ([json_to_yolo.py](src/preprocessing/json_to_yolo.py)) |
| 학습 | YOLOv8n, 640px, 100 epoch, RTX 3050에서 약 22시간 ([train.py](src/training/train.py)) |
| 추론 | letterbox, 클래스별 NMS, 좌표 복원을 NumPy·OpenCV로 구현 ([predict.py](src/inference/predict.py)) |
| API | 신뢰도 0.7 미만은 `needs_review` 표시, 업로드 10MB 제한 ([main.py](src/api/main.py)) |
| 배포 | 커밋 SHA로 이미지 태그, 클래스 38개 로드와 샘플 탐지 확인 후 반영 ([deploy.sh](deploy/deploy.sh)) |
| 운영 | 1 vCPU·2GB VM, 메모리 512MB 제한, Cloudflare Tunnel로 API 포트 비공개 ([compose.yaml](deploy/compose.yaml)) |

## 실행

```bash
git clone https://github.com/GangJiyeon/NutriSnap-ML.git
cd NutriSnap-ML
pip install -r requirements.txt

python -m pytest                     # 모델 파일 없이 실행 가능
uvicorn src.api.main:app --port 8000 # models/food_yolov8.onnx 필요
```

모델 파일과 학습 데이터는 저장소에 없습니다.

## 한계

- 접시가 여러 개인 사진은 잘 탐지하지 못합니다. 학습 이미지마다 음식이 한 종류뿐이었습니다.
- 접시별로 잘라 추론하면 스테이크 신뢰도가 0.01~0.03에서 0.76으로 올랐지만, 38종에 없는 음식을 잘못 분류해 기본으로 꺼두었습니다. ([실험 기록](docs/multi_plate.md))
- 실제 사진으로 만든 별도 평가셋이 없습니다.
- 서버가 1대라 배포할 때 잠깐 중단되고, 모델 파일은 직접 옮깁니다.

## 데이터 출처

이 결과물은 과학기술정보통신부의 재원으로 한국지능정보사회진흥원의 지원을 받아 구축된 "건강관리를 위한 음식 이미지" 데이터를 활용하였습니다. (AI-Hub, www.aihub.or.kr)
