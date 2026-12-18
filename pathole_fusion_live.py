import cv2
from ultralytics import YOLO
import pyttsx3


# =========================
# MODEL
# =========================

model = YOLO("runs/detect/train-4/weights/best.pt")


# =========================
# VOICE
# =========================

engine = pyttsx3.init()

engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)


# =========================
# CAMERA
# =========================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened")
    exit()


# =========================
# ULTRASONIC DATA
# =========================

DATA_FILE = r"C:\Users\sharu\Downloads\app\data.txt"

SAFE_DISTANCE = 30


# =========================
# VOICE CONTROL
# =========================

last_decision = ""


def speak(message):

    global last_decision

    # Speak ONLY when the decision changes
    if message != last_decision:

        print("VOICE:", message)

        engine.say(message)
        engine.runAndWait()

        last_decision = message


# =========================
# START
# =========================

print("Pathole + Ultrasonic + Voice Fusion Started")
print("Press Q to exit.")


# =========================
# MAIN LOOP
# =========================

while True:

    # -------------------------
    # CAMERA
    # -------------------------

    ret, frame = cap.read()

    if not ret:

        print("Camera frame failed")
        break


    # -------------------------
    # READ ULTRASONIC DATA
    # -------------------------

    try:

        with open(DATA_FILE, "r") as file:

            values = file.read().strip().split(",")

        front = float(values[0])
        left = float(values[1])
        right = float(values[2])
        back = float(values[3])

    except Exception:

        front = 0
        left = 0
        right = 0
        back = 0


    # -------------------------
    # PATHOLE DETECTION
    # -------------------------

    results = model(
        frame,
        conf=0.7,
        device=0,
        verbose=False
    )


    pathole_detected = False
    pathole_direction = None
    confidence = 0.0


    for result in results:

        if len(result.boxes) == 0:
            continue


        # Select highest-confidence detection
        best_box = max(
            result.boxes,
            key=lambda box: float(box.conf[0])
        )


        confidence = float(best_box.conf[0])


        x1, y1, x2, y2 = best_box.xyxy[0].tolist()


        image_width = frame.shape[1]

        center_x = (x1 + x2) / 2


        # -------------------------
        # PATHOLE POSITION
        # -------------------------

        if center_x < image_width / 3:

            pathole_direction = "LEFT"

        elif center_x < 2 * image_width / 3:

            pathole_direction = "CENTER"

        else:

            pathole_direction = "RIGHT"


        pathole_detected = True


        # -------------------------
        # DRAW BOUNDING BOX
        # -------------------------

        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 0, 255),
            2
        )


        cv2.putText(
            frame,
            f"PATHOLE {confidence:.2f}",
            (int(x1), int(y1) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )


    # =========================
    # DECISION ENGINE
    # =========================

    if not pathole_detected:

        decision = "PATH CLEAR"


    elif pathole_direction == "CENTER":

        # Both sides are safe
        if left > SAFE_DISTANCE and right > SAFE_DISTANCE:

            if left >= right:

                decision = "MOVE LEFT"

            else:

                decision = "MOVE RIGHT"


        # Only left side is safe
        elif left > SAFE_DISTANCE:

            decision = "MOVE LEFT"


        # Only right side is safe
        elif right > SAFE_DISTANCE:

            decision = "MOVE RIGHT"


        # Both sides blocked
        else:

            decision = "STOP - BOTH SIDES BLOCKED"


    elif pathole_direction == "LEFT":

        # Pothole on left → check right
        if right > SAFE_DISTANCE:

            decision = "MOVE RIGHT"

        else:

            decision = "STOP - RIGHT BLOCKED"


    else:

        # Pothole on right → check left
        if left > SAFE_DISTANCE:

            decision = "MOVE LEFT"

        else:

            decision = "STOP - LEFT BLOCKED"


    # =========================
    # VOICE MESSAGE
    # =========================

    if decision == "MOVE LEFT":

        voice_message = "Pothole ahead. Move left."


    elif decision == "MOVE RIGHT":

        voice_message = "Pothole ahead. Move right."


    elif decision == "STOP - BOTH SIDES BLOCKED":

        voice_message = "Pothole ahead. Stop. Both sides are blocked."


    elif decision == "STOP - RIGHT BLOCKED":

        voice_message = "Pothole ahead. Stop. Right side is blocked."


    elif decision == "STOP - LEFT BLOCKED":

        voice_message = "Pothole ahead. Stop. Left side is blocked."


    else:

        voice_message = None


    # =========================
    # SPEAK
    # =========================

    if voice_message:

        speak(voice_message)


    # =========================
    # DISPLAY SENSOR DATA
    # =========================

    cv2.putText(
        frame,
        f"Front: {front:.0f} cm",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Left: {left:.0f} cm",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Right: {right:.0f} cm",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Decision: {decision}",
        (20, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )


    # =========================
    # SHOW CAMERA
    # =========================

    cv2.imshow(
        "Pathole + Ultrasonic + Voice",
        frame
    )


    # =========================
    # EXIT
    # =========================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# =========================
# CLEANUP
# =========================

cap.release()

cv2.destroyAllWindows()

print("Fusion system stopped.")