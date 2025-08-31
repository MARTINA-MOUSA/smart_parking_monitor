import cv2
import numpy as np
from ultralytics import YOLO

class SmartParkingMonitor:
    def __init__(self, model_path="my_trained_model.pt"):
        # تحميل الموديل
        self.model = YOLO(model_path)
        self.class_names = self.model.names  # ['spaces', 'space-empty', 'space-occupied']

    def process_image(self, frame):
        # تشغيل الموديل على الصورة
        results = self.model(frame)

        occupied = 0
        free = 0

        # المرور على الـ boxes
        for result in results:
            for box in result.boxes:
                cls = int(box.cls)  # رقم الكلاس
                label = self.class_names[cls]

                # نعد بس المساحات المهمة
                if label == "space-occupied":
                    occupied += 1
                elif label == "space-empty":
                    free += 1

                # رسم البوكسات
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                color = (0, 0, 255) if label == "space-occupied" else (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        total = occupied + free
        return frame, occupied, free, total
