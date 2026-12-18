from ultralytics import YOLO

model = YOLO("runs/detect/train-4/weights/best.pt")

results = model("pathole_test.jpg", conf=0.5, device=0)

for result in results:

    if len(result.boxes) == 0:
        print("NO POTHOLE DETECTED")
        continue

    image_width = result.orig_shape[1]

    # Select the highest-confidence detection
    best_box = max(result.boxes, key=lambda box: float(box.conf[0]))

    x1, y1, x2, y2 = best_box.xyxy[0].tolist()

    center_x = (x1 + x2) / 2

    if center_x < image_width / 3:
        direction = "LEFT"
    elif center_x < 2 * image_width / 3:
        direction = "CENTER"
    else:
        direction = "RIGHT"

    confidence = float(best_box.conf[0])

    print("POTHOLE DETECTED")
    print(f"Position: {direction}")
    print(f"Confidence: {confidence:.2f}")