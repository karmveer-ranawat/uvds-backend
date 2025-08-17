import os
import cv2
import numpy as np
import face_recognition

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # points to mini_project_uvds/
STUDENTS_DIR = os.path.join(BASE_DIR, "backend", "data", "students")

class FaceRecognizer:
    def __init__(self, students_dir=STUDENTS_DIR, model="hog", tolerance=0.45):
        """
        Face recognizer for student attendance.
        :param students_dir: Directory containing student face images.
                             Each student should have a folder with images inside.
        :param model: Face detection model ("hog" = fast CPU, "cnn" = accurate but slower, needs GPU).
        :param tolerance: Distance threshold for face matching (lower = stricter).
        """
        self.students_dir = students_dir
        self.model = model
        self.tolerance = tolerance

        self.known_encodings = []
        self.known_names = []

        self.load_database()

    def _preprocess_image(self, image):
        """
        Ensures the image is 8-bit RGB before face_recognition.
        """
        if image is None:
            return None

        # Handle grayscale
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif len(image.shape) == 3:
            if image.shape[2] == 1:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            elif image.shape == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)

        # Ensure uint8 dtype
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)

        # Final validation
        if not (len(image.shape) == 3 and image.shape[2] == 3):
            return None

        return image

    def load_database(self):
        """
        Loads and encodes all student faces from students_dir.
        Expected structure:
            students_dir/
                student1/
                    img1.jpg
                    img2.png
                student2/
                    img1.jpg
        """
        print("[INFO] Loading student face database...")

        for student_name in os.listdir(self.students_dir):
            student_path = os.path.join(self.students_dir, student_name)

            if not os.path.isdir(student_path):
                continue

            for img_file in os.listdir(student_path):
                img_path = os.path.join(student_path, img_file)

                image = cv2.imread(img_path)
                image = self._preprocess_image(image)

                if image is None:
                    print(f"[WARNING] Could not read or process {img_path}, skipping...")
                    continue

                print(f"[DEBUG] img_path: {img_path}, dtype: {image.dtype}, shape: {image.shape}")
                encodings = face_recognition.face_encodings(image)
                if encodings:
                    self.known_encodings.append(encodings[0])
                    self.known_names.append(student_name)
                    print(f"[INFO] Loaded {student_name} from {img_file}")
                else:
                    print(f"[WARNING] No face found in {img_file}, skipping...")

        print(f"[INFO] Database loaded with {len(self.known_encodings)} students.")

    def recognize_faces(self, frame):
        """
        Detects and recognizes faces in a given frame.
        :param frame: Input image (BGR from OpenCV capture).
        :return: List of dicts: [{"name": str, "location": (top, right, bottom, left)}]
        """
        frame_rgb = self._preprocess_image(frame)
        if frame_rgb is None:
            return []

        face_locations = face_recognition.face_locations(frame_rgb, model=self.model)
        face_encodings = face_recognition.face_encodings(frame_rgb, face_locations)

        results = []

        for face_encoding, face_location in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(self.known_encodings, face_encoding, self.tolerance)
            face_distances = face_recognition.face_distance(self.known_encodings, face_encoding)

            name = "Unknown"
            if matches:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = self.known_names[best_match_index]

            results.append({
                "name": name,
                "location": face_location
            })

        return results
