import cv2
import os
from datetime import datetime
from ultralytics import YOLO

# 加载 YOLOv13 模型
model = YOLO(model=r'E:\yolo13\yolov13\runs\train\exp13\weights\best.pt')

# 创建保存图片的目录
save_dir = "detected_objects"
os.makedirs(save_dir, exist_ok=True)

# 打开视频捕获设备
cap = cv2.VideoCapture(0)  # 使用默认摄像头

# 设置视频帧大小
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

title = "YOLOv13 Inference"
cv2.namedWindow(title, cv2.WINDOW_NORMAL)
cv2.moveWindow(title, 200, 200)

# 用于避免连续保存相同画面的计时器
last_save_time = 0
save_interval = 2  # 两秒内不重复保存

while cap.isOpened():
    success, frame = cap.read()
    if success:
        # 运行YOLOv13推理
        results = model(frame)
        # 获取检测结果
        detections = results[0]

        # 检查是否有检测到目标
        if len(detections.boxes) > 0:
            # 获取当前时间
            current_time = datetime.now().timestamp()
            # 超过保存间隔才保存
            if current_time - last_save_time > save_interval:
                # 生成带时间戳的文件名
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                save_path = os.path.join(save_dir, f"detection_{timestamp}.jpg")
                # 保存带标注的帧
                annotated_frame = detections.plot()
                cv2.imwrite(save_path, annotated_frame)
                print(f"检测到目标，已保存至: {save_path}")
                last_save_time = current_time

        # 显示带标注的画面
        annotated_frame = detections.plot()
        cv2.imshow(title, annotated_frame)

        # 按q退出
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        break

# 释放资源
cap.release()
cv2.destroyAllWindows()