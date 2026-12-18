import cv2
from ultralytics import YOLO

# Load trained pathole model
model = YOLO("models/best.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened")
    exit()

print("Camera started. Press Q to exit.")

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame failed")
        break

    # YOLO detection
    results = model(
        frame,
        conf=0.7,
        device=0,
        verbose=False
    )

    for result in results:

        if len(result.boxes) == 0:
            continue

        # Select highest-confidence pathole
        best_box = max(
            result.boxes,
            key=lambda box: float(box.conf[0])
        )

        # Bounding box
        x1, y1, x2, y2 = best_box.xyxy[0].tolist()

        # Confidence
        confidence = float(best_box.conf[0])

        # Image width
        image_width = frame.shape[1]

        # Pathole center
        center_x = (x1 + x2) / 2

        # Determine position
        if center_x < image_width / 3:
            direction = "LEFT"

        elif center_x < 2 * image_width / 3:
            direction = "CENTER"

        else:
            direction = "RIGHT"

        # Safety action
        if direction == "CENTER":
            action = "SLOW DOWN - PATHOLE AHEAD"

        elif direction == "LEFT":
            action = "AVOID LEFT"

        else:
            action = "AVOID RIGHT"

        # Terminal output
        print(
            f"PATHOLE | {direction} | "
            f"Confidence: {confidence:.2f} | "
            f"Action: {action}"
        )

        # Draw bounding box
        cv2.rectangle(
            frame,
            (int(x1), int(y1)),
            (int(x2), int(y2)),
            (0, 255, 0),
            2
        )

        # Display detection
        label = f"PATHOLE {direction} {confidence:.2f}"

        cv2.putText(
            frame,
            label,
            (int(x1), max(int(y1) - 10, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        # Display action
        cv2.putText(
            frame,
            action,
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

    # Show webcam
    cv2.imshow("Pathole Detection", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# Cleanup
cap.release()
cv2.destroyAllWindows()

print("Camera stopped.")