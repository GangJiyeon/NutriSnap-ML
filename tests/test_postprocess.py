"""ONNX 추론 전처리(letterbox)/후처리(NMS, 좌표 복원) 테스트. 모델 파일 없이 돌아간다."""
import numpy as np
import pytest
from PIL import Image

from src.inference.predict import Detection, detect_foods, letterbox, postprocess, square_crop_box

NUM_CLASSES = 3


def _model_output(candidates: list[tuple[float, float, float, float, int, float]]) -> np.ndarray:
    """(cx, cy, w, h, class_id, score) 후보 목록을 YOLOv8 출력 모양 (1, 4+클래스수, 후보수)으로 만든다."""
    out = np.zeros((1, 4 + NUM_CLASSES, len(candidates)), dtype=np.float32)
    for i, (cx, cy, w, h, cls, score) in enumerate(candidates):
        out[0, :4, i] = [cx, cy, w, h]
        out[0, 4 + cls, i] = score
    return out


def test_letterbox_keeps_ratio_and_pads_center():
    tensor, ratio, (left, top) = letterbox(Image.new("RGB", (200, 100), "white"), 64)

    assert tensor.shape == (1, 3, 64, 64)
    assert ratio == pytest.approx(0.32)
    assert (left, top) == (0, 16)
    assert tensor[0, 0, 0, 0] == pytest.approx(114 / 255)  # 위쪽 패딩
    assert tensor[0, 0, 32, 32] == pytest.approx(1.0)  # 가운데는 원본(흰색)


def test_postprocess_drops_low_confidence():
    output = _model_output([(32, 32, 10, 10, 0, 0.1)])
    assert postprocess(output, 1.0, (0, 0), (64, 64)) == []


def test_postprocess_merges_overlapping_boxes_of_same_class():
    output = _model_output([(32, 32, 20, 20, 0, 0.9), (33, 33, 20, 20, 0, 0.8)])
    detections = postprocess(output, 1.0, (0, 0), (64, 64))

    assert len(detections) == 1
    assert detections[0].confidence == pytest.approx(0.9)


def test_postprocess_keeps_overlapping_boxes_of_different_classes():
    output = _model_output([(32, 32, 20, 20, 0, 0.9), (33, 33, 20, 20, 1, 0.8)])
    detections = postprocess(output, 1.0, (0, 0), (64, 64))

    assert sorted(d.class_id for d in detections) == [0, 1]


def test_postprocess_maps_boxes_back_to_original_image():
    # 200x100 원본을 64로 letterbox하면 ratio 0.32, 위쪽 패딩 16
    output = _model_output([(32, 32, 32, 16, 2, 0.9)])
    (detection,) = postprocess(output, 0.32, (0, 16), (200, 100))

    assert detection.class_id == 2
    assert detection.xyxy == pytest.approx([50.0, 25.0, 150.0, 75.0])


class _FakeDetector:
    """이미지 크기별로 정해둔 탐지 결과를 돌려준다 (전체 이미지와 크롭을 구분하기 위해)."""

    def __init__(self, results_by_size: dict[tuple[int, int], list[Detection]], names: dict[int, str]):
        self.results_by_size = results_by_size
        self.names = names

    def detect(self, image):
        return self.results_by_size.get(image.size, [])


def test_square_crop_box_is_square_and_stays_inside_image():
    # 가로로 긴 접시 (100x40) -> 한 변 110 정사각형, 이미지 오른쪽 밖으로 나가는 만큼 안쪽으로 밀림
    box = square_crop_box([200.0, 50.0, 300.0, 90.0], (300, 200))

    assert box == (190, 15, 300, 125)


def test_square_crop_box_is_clipped_when_image_is_too_small():
    assert square_crop_box([0.0, 10.0, 200.0, 40.0], (300, 50)) == (0, 0, 220, 50)


def test_detect_foods_skips_crops_when_only_one_plate():
    image = Image.new("RGB", (300, 200))
    food = _FakeDetector({(300, 200): [Detection(0, 0.9, [10, 10, 50, 50])]}, {0: "밥"})
    plates = _FakeDetector({(300, 200): [Detection(0, 0.9, [0, 0, 100, 100])]}, {0: "plate"})

    assert detect_foods(food, plates, image) == [(Detection(0, 0.9, [10, 10, 50, 50]), False)]


def test_detect_foods_finds_food_in_plate_crops_and_ignores_glasses():
    image = Image.new("RGB", (400, 200))
    plates = _FakeDetector(
        {(400, 200): [
            Detection(0, 0.9, [0.0, 0.0, 100.0, 100.0]),
            Detection(1, 0.8, [200.0, 0.0, 300.0, 100.0]),
            Detection(2, 0.9, [350.0, 0.0, 390.0, 100.0]),  # 잔: 잘라내지 않는다
        ]},
        {0: "plate", 1: "bowl", 2: "wine glass"},
    )
    # 크롭 크기 110x110 (양쪽 여백 5%). 크롭 안 좌표로 돌려준 박스가 원본 좌표로 옮겨져야 한다
    food = _FakeDetector({(110, 110): [Detection(0, 0.8, [10.0, 10.0, 20.0, 20.0])]}, {0: "스테이크"})

    results = detect_foods(food, plates, image)

    assert all(from_crop for _, from_crop in results)
    assert sorted(det.xyxy for det, _ in results) == [[10.0, 10.0, 20.0, 20.0], [205.0, 10.0, 215.0, 20.0]]


def test_detect_foods_prefers_full_image_result_over_same_food_in_crop():
    image = Image.new("RGB", (400, 200))
    plates = _FakeDetector(
        {(400, 200): [Detection(0, 0.9, [0.0, 0.0, 100.0, 100.0]), Detection(0, 0.9, [200.0, 0.0, 300.0, 100.0])]},
        {0: "plate"},
    )
    food = _FakeDetector(
        {
            (400, 200): [Detection(0, 0.7, [10.0, 10.0, 20.0, 20.0])],
            (110, 110): [Detection(0, 0.9, [10.0, 10.0, 20.0, 20.0])],
        },
        {0: "스테이크"},
    )

    results = detect_foods(food, plates, image)

    assert (Detection(0, 0.7, [10.0, 10.0, 20.0, 20.0]), False) in results
    assert len(results) == 2  # 첫 번째 접시 크롭의 중복은 합쳐지고, 두 번째 접시 크롭 결과만 남는다
