"""ONNX Runtime으로 YOLOv8 음식 탐지 모델을 실행한다 (서버에 PyTorch/ultralytics 불필요)."""
import ast
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from src.config import get_config

# ultralytics predict 기본값과 맞춤
CANDIDATE_CONF = 0.25
NMS_IOU = 0.7
PAD_COLOR = (114, 114, 114)

# 여러 접시 사진: 음식이 작게 찍혀 놓치므로 접시를 찾아 잘라낸 뒤 다시 추론한다
PLATE_CONF = 0.3
PLATE_NMS_IOU = 0.5  # plate/bowl/dish가 같은 그릇을 중복으로 잡는 경우가 많아 클래스 무관하게 합침
GLASS_CLASSES = {"wine glass", "glass", "cup"}  # 잔은 bowl로 오인되지 않게 따로 잡은 뒤 버린다
MIN_PLATES_FOR_CROP = 2  # 접시가 하나면 클로즈업 사진이라 전체 이미지 추론으로 충분
CROP_MARGIN = 0.05  # 넓히면 옆 접시/잔이 같이 들어와 오히려 점수가 떨어졌다
MERGE_IOU = 0.5


@dataclass
class Detection:
    class_id: int
    confidence: float
    xyxy: list[float]


def letterbox(image: Image.Image, size: int) -> tuple[np.ndarray, float, tuple[float, float]]:
    """비율을 유지한 채 size x size로 줄이고 남는 부분은 회색으로 채운다."""
    w, h = image.size
    ratio = min(size / w, size / h)
    new_w, new_h = round(w * ratio), round(h * ratio)
    pad_w, pad_h = (size - new_w) / 2, (size - new_h) / 2
    left, top = round(pad_w - 0.1), round(pad_h - 0.1)
    right, bottom = size - new_w - left, size - new_h - top

    # 학습 때와 같은 결과가 나오도록 ultralytics처럼 cv2 INTER_LINEAR로 리사이즈 (PIL은 안티앨리어싱이 달라 점수가 흔들림)
    resized = cv2.resize(np.asarray(image), (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=PAD_COLOR)
    tensor = padded.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    return tensor, ratio, (left, top)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """점수 높은 박스부터 남기고, 그와 많이 겹치는 박스는 버린다."""
    order = scores.argsort()[::-1]
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        x1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


def postprocess(
    output: np.ndarray,
    ratio: float,
    pad: tuple[float, float],
    image_size: tuple[int, int],
) -> list[Detection]:
    """모델 출력 (1, 4+클래스수, 후보수)을 원본 이미지 좌표의 탐지 결과로 바꾼다."""
    preds = output[0].T  # (후보수, 4+클래스수)
    class_scores = preds[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    confidences = class_scores[np.arange(len(preds)), class_ids]

    mask = confidences >= CANDIDATE_CONF
    preds, class_ids, confidences = preds[mask], class_ids[mask], confidences[mask]
    if not len(preds):
        return []

    cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    # 클래스별로 NMS 하기 위해 클래스마다 박스를 멀리 떨어뜨려 놓는 트릭
    offset_boxes = boxes + class_ids[:, None] * 4096
    keep = nms(offset_boxes, confidences, NMS_IOU)

    # letterbox 좌표 -> 원본 이미지 좌표
    left, top = pad
    img_w, img_h = image_size
    boxes = (boxes - [left, top, left, top]) / ratio
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, img_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, img_h)

    return [Detection(int(class_ids[i]), float(confidences[i]), boxes[i].tolist()) for i in keep]


class OnnxDetector:
    def __init__(self, model_path: str):
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = self.session.get_inputs()[0].shape[2]
        # ultralytics가 export 시 클래스 이름을 메타데이터에 dict 문자열로 넣어둔다
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.names: dict[int, str] = ast.literal_eval(metadata["names"])

    def detect(self, image: Image.Image) -> list[Detection]:
        tensor, ratio, pad = letterbox(image, self.input_size)
        output = self.session.run(None, {self.input_name: tensor})[0]
        return postprocess(output, ratio, pad, image.size)


@lru_cache
def get_model() -> OnnxDetector:
    config = get_config()
    return OnnxDetector(config["model_path"])


@lru_cache
def get_plate_model() -> OnnxDetector | None:
    """그릇 검출기. config에 없으면 접시별 크롭 없이 전체 이미지만 추론한다."""
    path = get_config().get("plate_model_path")
    return OnnxDetector(path) if path else None


def find_plates(plate_model: OnnxDetector, image: Image.Image) -> list[list[float]]:
    dets = [d for d in plate_model.detect(image) if d.confidence >= PLATE_CONF]
    if not dets:
        return []
    keep = nms(np.array([d.xyxy for d in dets]), np.array([d.confidence for d in dets]), PLATE_NMS_IOU)
    return [dets[i].xyxy for i in keep if plate_model.names[dets[i].class_id] not in GLASS_CLASSES]


def square_crop_box(box: list[float], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    """접시 박스를 감싸는 정사각형 영역. 옆으로 긴 접시를 그대로 자르면 letterbox 패딩이 커져 점수가 크게 떨어진다
    (학습 이미지는 정사각형에 가깝다). 이미지 밖으로 나가면 안쪽으로 밀어 넣는다."""
    x1, y1, x2, y2 = box
    img_w, img_h = image_size
    side = max(x2 - x1, y2 - y1) * (1 + 2 * CROP_MARGIN)
    side_w, side_h = min(side, img_w), min(side, img_h)
    left = min(max(0, (x1 + x2 - side_w) / 2), img_w - side_w)
    top = min(max(0, (y1 + y2 - side_h) / 2), img_h - side_h)
    return round(left), round(top), round(left + side_w), round(top + side_h)


def detect_foods(
    model: OnnxDetector,
    plate_model: OnnxDetector | None,
    image: Image.Image,
) -> list[tuple[Detection, bool]]:
    """(탐지 결과, 접시 크롭에서 나왔는지) 목록. 크롭 결과는 학습에 없던 음식도 아는 클래스로 확신하며 틀릴 수 있다."""
    results = [(det, False) for det in model.detect(image)]

    plates = find_plates(plate_model, image) if plate_model else []
    if len(plates) >= MIN_PLATES_FOR_CROP:
        for plate in plates:
            left, top, right, bottom = square_crop_box(plate, image.size)
            for det in model.detect(image.crop((left, top, right, bottom))):
                bx1, by1, bx2, by2 = det.xyxy
                shifted = Detection(det.class_id, det.confidence, [bx1 + left, by1 + top, bx2 + left, by2 + top])
                results.append((shifted, True))

    if not results:
        return []
    # 전체 이미지와 크롭, 또는 겹치는 크롭끼리 같은 음식을 중복으로 잡은 것을 합친다 (postprocess와 같은 클래스별 NMS 트릭).
    # 전체 이미지에서 이미 찾은 음식은 그 결과를 남기도록 우선순위를 준다
    boxes = np.array([det.xyxy for det, _ in results]) + np.array([[det.class_id * 4096] for det, _ in results])
    priority = np.array([det.confidence + (0 if from_crop else 1) for det, from_crop in results])
    keep = nms(boxes, priority, MERGE_IOU)
    return [results[i] for i in keep]


def predict_image(image_bytes: bytes) -> list[dict]:
    config = get_config()
    threshold = config["confidence_threshold"]
    max_detections = config["max_detections"]

    # 휴대폰 사진은 회전 정보를 EXIF에만 담고 있어 그대로 쓰면 옆으로 누운 이미지로 추론된다
    image = ImageOps.exif_transpose(Image.open(BytesIO(image_bytes))).convert("RGB")
    model = get_model()

    detections = []
    for det, from_crop in detect_foods(model, get_plate_model(), image):
        detection = {
            "food_name": model.names[det.class_id],
            "confidence": round(det.confidence, 2),
            "bbox": [round(v) for v in det.xyxy],
        }
        if det.confidence < threshold or from_crop:
            detection["needs_review"] = True
        detections.append(detection)

    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return detections[:max_detections]
