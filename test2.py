import warnings

# 忽略requests库的依赖警告
warnings.filterwarnings("ignore", category=UserWarning, module="requests")

from ultralytics import YOLO
from multiprocessing import freeze_support, set_start_method


def main():
    # 加载YOLOv13模型
    model = YOLO("E:/yolo13/yolov13/runs/train/exp17/weights/best.pt")  # 确保模型文件存在于当前目录或提供完整路径

    # 配置验证参数，针对Windows系统优化
    val_params = {
        "data": "E:/yolo13/yolov13/data/data.yaml",  # 数据配置文件路径
        "workers": 2,  # Windows下建议设置较小的worker数量
        "batch": 8,  # 根据GPU内存调整批次大小
        "device": 0,  # 使用第0号GPU（如果有多个GPU可调整）
        "verbose": True  # 显示详细日志
    }

    # 执行验证
    results = model.val(**val_params)

    # 打印关键性能指标
    print("\n" + "=" * 50)
    print("模型性能评估指标")
    print("=" * 50)

    # 类别相关指标
    print(f"检测到的类别索引: {results.ap_class_index}")

    # 精度相关指标
    print(f"所有类别的平均精度: {results.box.all_ap}")
    print(f"mAP@0.5 (IoU=0.50时的平均精度): {results.box.map50:.4f}")
    print(f"mAP@0.5:0.95 (IoU从0.5到0.95的平均精度): {results.box.map:.4f}")

    # 召回率相关指标
    print(f"平均召回率: {results.box.mr:.4f}")
    print(f"每个类别的召回率: {results.box.recall}")

    # 其他重要指标
    print(f"精确率: {results.box.mp:.4f}")  # mean precision
    print(f"F1分数: {results.box.f1:.4f}")  # F1 score

    print("=" * 50 + "\n")


if __name__ == "__main__":
    # Windows系统多进程支持
    freeze_support()

    # 强制使用spawn启动方法（Windows推荐）
    try:
        set_start_method('spawn')
    except RuntimeError:
        pass  # 如果已经设置过则忽略

    # 运行主函数
    main()
