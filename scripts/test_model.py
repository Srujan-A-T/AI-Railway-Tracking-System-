from ultralytics import YOLO
import cv2

model = YOLO("best.pt")
cap = cv2.VideoCapture("test.mp4")
if not cap.isOpened():
    print("Cannot open test.mp4 - check the file name and location")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = model(frame, conf=0.4, verbose=False)[0]
    cv2.imshow("best.pt", res.plot())
    if cv2.waitKey(1) == 27:      # Esc to quit
        break

cap.release()
cv2.destroyAllWindows()