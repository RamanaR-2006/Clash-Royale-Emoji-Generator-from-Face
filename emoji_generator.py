"""
Clash Royale Emoji Generator from Face
Real-time emotion detection that maps facial expressions to Clash Royale emojis
"""

import sys
import io

# Fix Windows console encoding issues
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import cv2
import numpy as np
from deepface import DeepFace
import os
import time


class EmotionEmojiMapper:
    """Maps detected emotions to Clash Royale emoji files"""

    def __init__(self, emoji_folder="Clash-Royale-Emoji-Generator-from-Face\emojis"):
        self.emoji_folder = emoji_folder
        self.emotion_mapping = {
            'happy': 'happy.png',
            'sad': 'sad.png',
            'angry': 'angry.png',
            'surprise': 'surprise.png',
            'fear': 'fear.png',
            'neutral': 'neutral.png',
            'disgust': 'disgust.png'
        }
        self.emoji_cache = {}
        self.load_emojis()

    def load_emojis(self):
        """Load emoji images into memory"""
        if not os.path.exists(self.emoji_folder):
            print(f"Warning: {self.emoji_folder} folder not found")
            return

        for emotion, filename in self.emotion_mapping.items():
            filepath = os.path.join(self.emoji_folder, filename)
            if os.path.exists(filepath):
                emoji_img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
                self.emoji_cache[emotion] = emoji_img
                print(f"Loaded emoji for {emotion}")
            else:
                print(f"Warning: {filename} not found in {self.emoji_folder}")

    def get_emoji(self, emotion):
        """Get the emoji image for a given emotion"""
        return self.emoji_cache.get(emotion.lower())


class FaceEmotionDetector:
    """Detects faces and emotions in real-time from webcam"""

    def __init__(self):
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.emoji_mapper = EmotionEmojiMapper()
        self.last_emotion = None
        self.emotion_cooldown = 0.5  # Seconds between emotion detections
        self.last_detection_time = 0

    def detect_emotion(self, face_img):
        """Detect emotion from face image using DeepFace"""
        try:
            result = DeepFace.analyze(
                face_img,
                actions=['emotion'],
                enforce_detection=False,
                silent=True
            )

            if isinstance(result, list):
                result = result[0]

            dominant_emotion = result['dominant_emotion']
            return dominant_emotion
        except Exception as e:
            print(f"Error detecting emotion: {e}")
            return None

    def create_emoji_display(self, emoji_img, window_size=(400, 400)):
        """Create a display frame for the emoji"""
        # Create a white background
        display = np.ones((window_size[1], window_size[0], 3), dtype=np.uint8) * 255

        if emoji_img is None:
            # Display "No Emoji" text
            cv2.putText(
                display,
                "No Emoji",
                (100, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 0),
                2
            )
            return display

        # Resize emoji to fit the display
        emoji_h, emoji_w = emoji_img.shape[:2]
        max_size = min(window_size) - 50

        scale = min(max_size / emoji_w, max_size / emoji_h)
        new_w = int(emoji_w * scale)
        new_h = int(emoji_h * scale)

        emoji_resized = cv2.resize(emoji_img, (new_w, new_h))

        # Center the emoji
        x_offset = (window_size[0] - new_w) // 2
        y_offset = (window_size[1] - new_h) // 2

        # Handle transparency if emoji has alpha channel
        if emoji_resized.shape[2] == 4:
            alpha = emoji_resized[:, :, 3] / 255.0
            for c in range(3):
                display[y_offset:y_offset+new_h, x_offset:x_offset+new_w, c] = (
                    alpha * emoji_resized[:, :, c] +
                    (1 - alpha) * display[y_offset:y_offset+new_h, x_offset:x_offset+new_w, c]
                )
        else:
            display[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = emoji_resized[:, :, :3]

        return display

    def run(self):
        """Main loop for real-time emotion detection"""
        cap = cv2.VideoCapture(0)

        print("\n=== Clash Royale Emoji Generator ===")
        print("Press 'q' to quit")
        print("Make sure you have emoji images in the 'emojis' folder:")
        print("  - happy.png, sad.png, angry.png, surprise.png,")
        print("  - fear.png, neutral.png, disgust.png\n")

        # Create windows
        cv2.namedWindow('Webcam - Face Detection')
        cv2.namedWindow('Clash Royale Emoji')

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect faces
            faces = self.face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100)
            )

            current_time = time.time()

            for (x, y, w, h) in faces:
                # Draw rectangle around face
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

                # Detect emotion (with cooldown to avoid constant processing)
                if current_time - self.last_detection_time > self.emotion_cooldown:
                    face_roi = frame[y:y+h, x:x+w]
                    emotion = self.detect_emotion(face_roi)

                    if emotion:
                        self.last_emotion = emotion
                        self.last_detection_time = current_time

                # Display current emotion text
                if self.last_emotion:
                    cv2.putText(
                        frame,
                        f"Emotion: {self.last_emotion}",
                        (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,
                        (0, 255, 0),
                        2
                    )

            # Display the webcam frame
            cv2.imshow('Webcam - Face Detection', frame)

            # Display the emoji in separate window
            emoji_img = self.emoji_mapper.get_emoji(self.last_emotion) if self.last_emotion else None
            emoji_display = self.create_emoji_display(emoji_img)

            # Add emotion label to emoji window
            if self.last_emotion:
                cv2.putText(
                    emoji_display,
                    f"Emotion: {self.last_emotion.upper()}",
                    (50, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 0),
                    2
                )

            cv2.imshow('Clash Royale Emoji', emoji_display)

            # Check for quit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Cleanup
        cap.release()
        cv2.destroyAllWindows()


def main():
    detector = FaceEmotionDetector()
    detector.run()


if __name__ == "__main__":
    main()
