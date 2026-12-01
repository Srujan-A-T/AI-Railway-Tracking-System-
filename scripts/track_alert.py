import cv2, json, time, os
import numpy as np
from ultralytics import YOLO
from lora_packet import encode, decode

VIDEO = "test.mp4"
CONF = 0.45              # raise to 0.55 if you get false alarms
OVERLAP_MIN = 0.20       # share of the object's bottom strip that must be on the track
STRIP = 0.35             # bottom 35% of the box (the part touching the ground)
COOLDOWN = 5             # seconds between alerts (demo value; use 30 in the field)
NODE_ID = 7

model = YOLO("best.pt")
cap = cv2.VideoCapture(VIDEO)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

cfg = json.load(open("track.json"))
sx, sy = W / cfg["size"][0], H / cfg["size"][1]
poly = np.array([[int(x * sx), int(y * sy)] for x, y in cfg["points"]], np.int32)
mask = np.zeros((H, W), np.uint8)
cv2.fillPoly(mask, [poly], 255)

def overlap(box):
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, x2 = max(x1, 0), min(x2, W)
    y2 = min(y2, H)
    y1 = max(int(y2 - (y2 - y1) * STRIP), 0)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    region = mask[y1:y2, x1:x2]
    return np.count_nonzero(region) / region.size

os.makedirs("alerts", exist_ok=True)
hits, last_sent, seq = 0, 0, 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = model(frame, conf=CONF, verbose=False)[0]
    cv2.polylines(frame, [poly], True, (0, 255, 0), 2)

    found = None
    for b in res.boxes:
        box = b.xyxy[0].tolist()
        name = model.names[int(b.cls)]
        on_track = overlap(box) >= OVERLAP_MIN
        x1, y1, x2, y2 = [int(v) for v in box]
        color = (0, 0, 255) if on_track else (255, 150, 0)     # red = on track, blue = beside
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{name} {float(b.conf):.2f}", (x1, max(y1 - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if on_track and found is None:
            found = (name, float(b.conf))

    hits = min(hits + 1, 5) if found else max(hits - 1, 0)
    now = time.time()

    if hits >= 3 and now - last_sent > COOLDOWN:
        seq += 1
        packet = encode(NODE_ID, found[0], found[1], seq)
        print("\nNODE sends  :", packet.hex(), f"({len(packet)} bytes)")
        info = decode(packet)                     # station side
        print(f"STATION gets: ALERT! {info['class'].upper()} on track | node {info['node']} "
              f"| conf {info['confidence']}% | {info['time']} | seq {info['seq']}")
        cv2.imwrite(f"alerts/alert_{seq}_{found[0]}.jpg", frame)
        last_sent = now

    if hits >= 3:
        cv2.putText(frame, "ALERT: OBJECT ON TRACK", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

    cv2.imshow("track alert", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()