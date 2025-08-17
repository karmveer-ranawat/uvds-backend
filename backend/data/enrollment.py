# tools/enroll_capture.py
import cv2, os, time

student_folder = input("Enter folder name (e.g., CyberWizard_23CSE042): ").strip()
out_dir = os.path.join("students", student_folder)
os.makedirs(out_dir, exist_ok=True)

cap = cv2.VideoCapture(0)
i = 1
print("Press SPACE to capture, ESC to exit.")
while True:
    ret, frame = cap.read()
    if not ret: break
    cv2.imshow("Enroll - Capture", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC
        break
    if key == 32:  # SPACE
        path = os.path.join(out_dir, f"{int(time.time())}_{i}.jpg")
        cv2.imwrite(path, frame)
        print("Saved:", path)
        i += 1

cap.release()
cv2.destroyAllWindows()
