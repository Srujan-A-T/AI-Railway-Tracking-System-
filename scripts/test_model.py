from ultralytics import YOLO
import cv2
import time
import torch

torch.set_num_threads(4)

model = YOLO("best.pt")
cap = cv2.VideoCapture("test.mp4")

if not cap.isOpened():
    print("Cannot open test.mp4")
    exit()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    start = time.time()

    res = model(frame, conf=0.4, imgsz=256
, verbose=False)[0]

    elapsed = time.time() - start
    fps = 1 / elapsed if elapsed > 0 else 0

    output = res.plot()

    cv2.putText(
        output,
        f"FPS: {fps:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("PRAHARI - Object Detection", output)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
