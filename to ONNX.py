from ultralytics import YOLO

# 加载模型
model = YOLO(r"E:\yolo13\yolov13\runs\train\exp17\weights\best.pt")

# 导出模型为ONNX格式
model.export(
    format="onnx",          # 导出格式为ONNX
    imgsz=640,              # 输入图像尺寸，根据模型训练时的设置调整
    half=False,             # 不使用FP16量化
    int8=False,             # 不使用INT8量化（如需更小模型可设为True）
    dynamic=True,           # 支持动态输入尺寸
    simplify=True,          # 简化ONNX模型结构
    opset=12                # ONNX算子集版本，12是兼容性较好的选择
)
