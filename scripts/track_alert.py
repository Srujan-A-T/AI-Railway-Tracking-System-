import cv2
import time
import os
import json
import serial
import numpy as np

from ultralytics import YOLO
from lora_packet import encode


# ==================================================
# PRAHARI CONFIGURATION
# ==================================================

VIDEO = "test.mp4"
MODEL_PATH = "best_ncnn_model"
TRACK_FILE = "track.json"

CONF = 0.45

# Minimum percentage of bottom strip overlapping track
OVERLAP_MIN = 0.20

# Bottom portion of animal bounding box
STRIP = 0.35

# Minimum consecutive detections
REQUIRED_HITS = 3

# Minimum time between LoRa alerts
COOLDOWN = 5

NODE_ID = 7


# ==================================================
# LORA CONFIGURATION
# ==================================================

LORA_PORT = "/dev/serial0"
LORA_BAUD = 9600


# ==================================================
# TRACK OVERLAP CALCULATION
# ==================================================

def calculate_overlap(box, track_mask):

    x1, y1, x2, y2 = box

    height, width = track_mask.shape

    # Keep coordinates inside the frame
    x1 = max(0, min(width, x1))
    x2 = max(0, min(width, x2))

    y1 = max(0, min(height, y1))
    y2 = max(0, min(height, y2))

    box_height = y2 - y1

    if box_height <= 0 or x2 <= x1:
        return 0.0

    # Select bottom 35% of bounding box
    strip_y1 = int(y2 - box_height * STRIP)

    strip_y1 = max(0, min(height, strip_y1))

    roi = track_mask[strip_y1:y2, x1:x2]

    if roi.size == 0:
        return 0.0

    total_pixels = roi.size

    track_pixels = cv2.countNonZero(roi)

    overlap = track_pixels / total_pixels

    return overlap
# ==================================================
# INITIALIZATION
# ==================================================

print("\n====================================")
print("       PRAHARI INITIALIZATION")
print("====================================")

lora = None
cap = None

try:

    # ----------------------------------------------
    # CONNECT LORA
    # ----------------------------------------------

    lora = serial.Serial(
        port=LORA_PORT,
        baudrate=LORA_BAUD,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        timeout=1
    )

    print("[OK] LoRa transmitter connected.")

    # ----------------------------------------------
    # LOAD NCNN MODEL
    # ----------------------------------------------

    model = YOLO(
        MODEL_PATH,
        task="detect"
    )

    print("[OK] NCNN model loaded.")

    print("Model classes:", model.names)

    # ----------------------------------------------
    # LOAD TRACK CONFIGURATION
    # ----------------------------------------------

    with open(TRACK_FILE, "r") as f:
        cfg = json.load(f)

    reference_width, reference_height = cfg["size"]

    track_points = np.array(
        cfg["points"],
        dtype=np.float32
    )

    if len(track_points) < 3:
        raise ValueError("Track polygon must contain at least 3 points.")

    print("[OK] Track boundary loaded.")

    # ----------------------------------------------
    # OPEN VIDEO
    # ----------------------------------------------

    cap = cv2.VideoCapture(VIDEO)

    if not cap.isOpened():
        raise RuntimeError("Cannot open test.mp4")

    print("[OK] Test video opened.")

    os.makedirs("alerts", exist_ok=True)

    # ----------------------------------------------
    # VARIABLES
    # ----------------------------------------------

    last_sent = 0

    seq = 0

    hits = 0

    print("\n====================================")
    print(" PRAHARI ANIMAL-ON-TRACK DETECTION")
    print("====================================\n")


    # ==================================================
    # MAIN DETECTION LOOP
    # ==================================================

    while True:

        ok, frame = cap.read()

        if not ok:

            print("Video completed.")
            break

        H, W = frame.shape[:2]

        # ----------------------------------------------
        # SCALE TRACK POLYGON TO VIDEO SIZE
        # ----------------------------------------------

        sx = W / reference_width
        sy = H / reference_height

        poly = track_points.copy()

        poly[:, 0] *= sx
        poly[:, 1] *= sy

        poly = poly.astype(np.int32)

        # ----------------------------------------------
        # CREATE TRACK MASK
        # ----------------------------------------------

        track_mask = np.zeros(
            (H, W),
            dtype=np.uint8
        )

        cv2.fillPoly(
            track_mask,
            [poly],
            255
        )

        # Draw railway-track boundary
        cv2.polylines(
            frame,
            [poly],
            True,
            (0, 255, 255),
            2
        )

        # ----------------------------------------------
        # YOLO OBJECT DETECTION
        # ----------------------------------------------

        results = model(
            frame,
            conf=CONF,
            verbose=False
        )[0]

        found = None
	# ----------------------------------------------
        # ANIMAL-ONLY DETECTION
        # ----------------------------------------------

        for b in results.boxes:

            class_id = int(b.cls)

            name = str(
                model.names[class_id]
            ).lower()

            confidence = float(b.conf)

            # Ignore everything except animals
            if name != "animal":
                continue

            x1, y1, x2, y2 = map(
                int,
                b.xyxy[0].tolist()
            )

            # ------------------------------------------
            # CHECK ANIMAL POSITION AGAINST TRACK
            # ------------------------------------------

            overlap = calculate_overlap(
                (x1, y1, x2, y2),
                track_mask
            )

            # Animal must overlap track sufficiently
            if overlap < OVERLAP_MIN:
                continue

            # ------------------------------------------
            # DRAW ANIMAL DETECTION
            # ------------------------------------------

            color = (0, 0, 255)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                f"ANIMAL {confidence:.2f}",
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            # Select highest confidence animal
            if found is None or confidence > found[1]:

                found = ("animal", confidence)
	# ----------------------------------------------
        # CONSECUTIVE DETECTION CHECK
        # ----------------------------------------------

        if found is not None:

            hits += 1

        else:

            hits = 0

        # ----------------------------------------------
        # LORA ALERT TRANSMISSION
        # ----------------------------------------------

        now = time.time()

        if (
            found is not None
            and hits >= REQUIRED_HITS
            and now - last_sent >= COOLDOWN
        ):

            seq += 1

            packet = encode(
                NODE_ID,
                found[0],
                found[1],
                seq
            )

            # Add synchronization header
            lora.write(
                b'\xAA\x55' + packet
            )

            lora.flush()

            print("\n================================")
            print("   PRAHARI ANIMAL ALERT")
            print("================================")

            print("Node ID       :", NODE_ID)

            print("Object        :", found[0])

            print(
                "Confidence    :",
                round(found[1] * 100, 2),
                "%"
            )

            print("Sequence      :", seq)

            print("Packet        :", packet.hex())

            print("================================")

            # ------------------------------------------
            # SAVE DETECTION IMAGE
            # ------------------------------------------

            image_path = (
                f"alerts/alert_{seq}_animal.jpg"
            )

            cv2.imwrite(
                image_path,
                frame
            )

            print("Image saved:", image_path)

            last_sent = now

            hits = 0

        # ----------------------------------------------
        # DISPLAY STATUS
        # ----------------------------------------------

        if found is not None:

            cv2.putText(
                frame,
                "ANIMAL ON TRACK",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        else:

            cv2.putText(
                frame,
                "NO ANIMAL ON TRACK",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

        # Display video
        cv2.imshow(
            "PRAHARI - ANIMAL ON TRACK",
            frame
        )

        # Press ESC to exit
        if cv2.waitKey(1) == 27:
            break


except KeyboardInterrupt:

    print("\nPRAHARI stopped by user.")


except Exception as e:

    print("\nERROR:", e)


finally:

    if cap is not None:
        cap.release()

    cv2.destroyAllWindows()

    if lora is not None and lora.is_open:
        lora.close()

    print("\nLoRa connection closed.")

    print("PRAHARI test completed.")
