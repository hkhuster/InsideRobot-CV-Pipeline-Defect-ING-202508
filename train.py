import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(model=r'E:\yolo13\yolov13\runs\train\exp2\weights\best.pt')
    model.load('yolov13n.pt') # 加载预训练权重,改进或者做对比实验时候不建议打开，因为用预训练模型整体精度没有很明显的提升
    model.train(data=r'E:\yolo13\yolov13\data.yaml',
                imgsz=640,
                epochs=120,
                batch=20,
                workers=8,
                device='',
                optimizer='SGD',
                close_mosaic=10,
                resume=True,
                project='runs/train',
                name='exp',
                single_cls=False,
                cache=False,
                )
