from ultralytics import YOLO

# Load trained pathole model
model = YOLO("runs/detect/train-4/weights/best.pt")

# Read ultrasonic values
with open(r"C:\Users\sharu\Downloads\app\data.txt", "r") as file:
    values = file.read().strip().split(",")

front = float(values[0])
left = float(values[1])
right = float(values[2])
back = float(values[3])

print("\n--- SENSOR DATA ---")
print(f"Front : {front} cm")
print(f"Left  : {left} cm")
print(f"Right : {right} cm")
print(f"Back  : {back} cm")

# Detect pathole from test image
results = model("pathole_test.jpg", conf=0.7, device=0, verbose=False)

pathole_detected = False
pathole_direction = None
confidence = 0.0

for result in results:

    if len(result.boxes) == 0:
        continue

    pathole_detected = True

    # Highest confidence detection
    best_box = max(
        result.boxes,
        key=lambda box: float(box.conf[0])
    )

    confidence = float(best_box.conf[0])

    x1, y1, x2, y2 = best_box.xyxy[0].tolist()

    image_width = result.orig_shape[1]
    center_x = (x1 + x2) / 2

    if center_x < image_width / 3:
        pathole_direction = "LEFT"

    elif center_x < 2 * image_width / 3:
        pathole_direction = "CENTER"

    else:
        pathole_direction = "RIGHT"


print("\n--- PATHOLE DETECTION ---")

if not pathole_detected:

    print("No pathole detected.")
    print("Decision: CONTINUE")

else:

    print(f"Pathole       : DETECTED")
    print(f"Position      : {pathole_direction}")
    print(f"Confidence    : {confidence:.2f}")

    # Safety decision
    SAFE_DISTANCE = 30

    if pathole_direction == "CENTER":

        if left > SAFE_DISTANCE and right > SAFE_DISTANCE:

            if left >= right:
                decision = "MOVE LEFT"
            else:
                decision = "MOVE RIGHT"

        elif left > SAFE_DISTANCE:

            decision = "MOVE LEFT"

        elif right > SAFE_DISTANCE:

            decision = "MOVE RIGHT"

        else:

            decision = "STOP - BOTH SIDES BLOCKED"

    elif pathole_direction == "LEFT":

        if right > SAFE_DISTANCE:
            decision = "MOVE RIGHT"
        else:
            decision = "STOP - RIGHT SIDE BLOCKED"

    else:  # RIGHT

        if left > SAFE_DISTANCE:
            decision = "MOVE LEFT"
        else:
            decision = "STOP - LEFT SIDE BLOCKED"

    print(f"Decision      : {decision}")