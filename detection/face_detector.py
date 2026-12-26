import cv2
from config import MIN_FACE_SIZE, FACE_PADDING


class HaarFaceDetector:
    """Lightweight frontal-face detector; not robust to all poses or occlusions."""

    def __init__(self, min_face_size=MIN_FACE_SIZE):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError("Không tải được Haar cascade từ OpenCV.")
        self.min_face_size = min_face_size

    def detect(self, rgb_image):
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        boxes = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(self.min_face_size, self.min_face_size))
        return [(int(x), int(y), int(w), int(h)) for x, y, w, h in boxes]


def crop_with_padding(rgb_image, box, padding=FACE_PADDING):
    h, w = rgb_image.shape[:2]
    x, y, bw, bh = box
    px, py = int(bw * padding), int(bh * padding)
    x1, y1 = max(0, x - px), max(0, y - py)
    x2, y2 = min(w, x + bw + px), min(h, y + bh + py)
    return rgb_image[y1:y2, x1:x2]
