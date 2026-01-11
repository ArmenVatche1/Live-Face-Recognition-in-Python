import threading
import cv2
from deepface import DeepFace

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

counter = 0
face_match = False

reference_img = cv2.imread("IMG_5928.jpg")
if reference_img is None:
    raise RuntimeError("Reference image not found / couldn't be loaded. Check filename/path.")

# Optional: resize reference to speed things up
# reference_img = cv2.resize(reference_img, (640, 480))

lock = threading.Lock()
verifying = False

def check_face(frame):
    global face_match, verifying

    try:
        # Convert BGR -> RGB for DeepFace
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ref_rgb = cv2.cvtColor(reference_img, cv2.COLOR_BGR2RGB)

        result = DeepFace.verify(
            img1_path=frame_rgb,
            img2_path=ref_rgb,
            detector_backend="opencv",
            enforce_detection=False,   # set True later if detection is solid
            model_name="VGG-Face"
        )

        with lock:
            face_match = bool(result["verified"])

        # Debug (helps you tune thresholds)
        print("verified:", result["verified"],
              "distance:", result.get("distance"),
              "threshold:", result.get("threshold"))

    except Exception as e:
        with lock:
            face_match = False
        print("verify error:", e)

    finally:
        verifying = False


print("Opening camera... (press 'q' to quit, 's' to save reference)")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        cv2.imwrite("IMG_5928.jpg", frame)
        reference_img = frame.copy()
        print("Saved new reference IMG_5928.jpg from webcam.")

    if key == ord("q"):
        break

    if counter % 30 == 0 and not verifying:
        verifying = True
        threading.Thread(target=check_face, args=(frame.copy(),), daemon=True).start()
    counter += 1

    with lock:
        match_now = face_match

    cv2.putText(frame, "MATCH" if match_now else "NO MATCH",
                (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 2,
                (0, 255, 0) if match_now else (0, 0, 255), 3)

    cv2.imshow("video", frame)

cap.release()
cv2.destroyAllWindows()
