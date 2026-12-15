"""YOLO-World를 그릇 클래스로 고정해 ONNX로 변환한다 (여러 접시 사진에서 접시별로 잘라 추론하는 데 쓴다).

클래스를 고정해서 export하면 출력 형식이 일반 YOLOv8과 같아져 서버의 OnnxDetector를 그대로 쓸 수 있다.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics import YOLOWorld

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# 음식이 담긴 그릇 + 잔/컵. 잔/컵을 따로 잡아둬야 와인잔을 bowl로 착각해 잘라내는 일이 줄어든다 (서버에서 버림)
CLASSES = ["plate", "bowl", "dish", "tray", "cutting board", "wine glass", "glass", "cup"]


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO-World 그릇 검출기를 ONNX로 변환")
    parser.add_argument("--weights", default="yolov8s-worldv2.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "models" / "plate_yoloworld.onnx")
    args = parser.parse_args()

    model = YOLOWorld(args.weights)
    model.set_classes(CLASSES)
    exported_path = model.export(format="onnx", imgsz=args.imgsz)
    shutil.move(exported_path, args.output)
    print(f"ONNX 모델 저장: {args.output}")


if __name__ == "__main__":
    main()
