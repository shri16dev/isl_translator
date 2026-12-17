"""
common.py - Shared pipeline components for ISL Word Recognition.

Single source of truth for:
- Vocabulary (SIGNS)
- 2-Hand Landmark extraction & scale/translation normalization (FR-004)
- DirectShow & fallback Camera initialization (FR-013)
- MediaPipe Hands wrapper (max_num_hands=2)
- Hand drawing utilities
- Smoothing & sentence construction logic (FR-008)
"""

import time
import cv2
import numpy as np
import mediapipe as mp

# Default vocabulary without 'what' and 'you'
SIGNS = [
    "food",
    "help",
    "water",
    "how",
    "school",
    "nice",
    "not",
    "thank_you",
    "hurt",
    "crying",
    "do",
    "that",
    "really",
    "tell",
    "old_age",
    "i_me",
    "go",
    "angry",
    "someone",
    "take_care"
]

NUM_HANDS = 2
LANDMARKS_PER_HAND = 21
COORDS_PER_LANDMARK = 3
HAND_FEATURE_DIM = LANDMARKS_PER_HAND * COORDS_PER_LANDMARK  # 63
TOTAL_FEATURE_DIM = NUM_HANDS * HAND_FEATURE_DIM            # 126

# Multilingual dictionary: ISL label -> English, Kannada Script, Phonetic
TRANSLATIONS = {
    "food": {"en": "Food", "kn": "ಊಟ", "phonetic": "Oota"},
    "help": {"en": "Help", "kn": "ಸಹಾಯ", "phonetic": "Sahaaya"},
    "water": {"en": "Water", "kn": "ನೀರು", "phonetic": "Neeru"},
    "how": {"en": "How", "kn": "ಹೇಗೆ", "phonetic": "Heege"},
    "school": {"en": "School", "kn": "ಶಾಲೆ", "phonetic": "Shaale"},
    "nice": {"en": "Nice", "kn": "ಚೆನ್ನಾಗಿದೆ", "phonetic": "Chennagide"},
    "not": {"en": "Not / No", "kn": "ಇಲ್ಲ", "phonetic": "Illa"},
    "thank_you": {"en": "Thank You", "kn": "ಧನ್ಯವಾದಗಳು", "phonetic": "Dhanyavaadagalu"},
    "hurt": {"en": "Hurt / Pain", "kn": "ನೋವು", "phonetic": "Novu"},
    "crying": {"en": "Crying", "kn": "ಅಳುವುದು", "phonetic": "Aluvudu"},
    "do": {"en": "Do", "kn": "ಮಾಡು", "phonetic": "Maadu"},
    "that": {"en": "That", "kn": "ಅದು", "phonetic": "Adu"},
    "really": {"en": "Really", "kn": "ನಿಜವಾಗಿಯೂ", "phonetic": "Nijavaagiyoo"},
    "tell": {"en": "Tell", "kn": "ಹೇಳು", "phonetic": "Heelu"},
    "old_age": {"en": "Old Age", "kn": "ವಯಸ್ಸಾದವರು", "phonetic": "Vayassaadavaru"},
    "i_me": {"en": "I / Me", "kn": "ನಾನು", "phonetic": "Naanu"},
    "go": {"en": "Go", "kn": "ಹೋಗು", "phonetic": "Hogu"},
    "angry": {"en": "Angry", "kn": "ಕೋಪ", "phonetic": "Kopa"},
    "someone": {"en": "Someone", "kn": "ಯಾರೋ", "phonetic": "Yaaro"},
    "take_care": {"en": "Take Care", "kn": "ಕಾಳಜಿ ವಹಿಸಿ", "phonetic": "Kaalaji Vahisi"},
    "what": {"en": "What", "kn": "ಏನು", "phonetic": "Yenu"},
    "you": {"en": "You", "kn": "ನೀವು", "phonetic": "Neevu"},
}


def pretty(label: str) -> str:
    """Format a label for display (e.g. 'thank_you' -> 'Thank You')."""
    if not label:
        return ""
    trans = TRANSLATIONS.get(label.lower())
    if trans:
        return trans["en"]
    return label.replace("_", " ").title()


def get_kannada(label: str) -> str:
    """Returns Kannada script translation for label, or empty string."""
    if not label:
        return ""
    trans = TRANSLATIONS.get(label.lower())
    return trans["kn"] if trans else ""


def get_phonetic(label: str) -> str:
    """Returns phonetic transliteration for label, or empty string."""
    if not label:
        return ""
    trans = TRANSLATIONS.get(label.lower())
    return trans["phonetic"] if trans else ""


def translate_dual(label: str) -> str:
    """Returns combined 'English | Kannada (Phonetic)' string."""
    if not label:
        return ""
    trans = TRANSLATIONS.get(label.lower())
    if trans:
        return f"{trans['en']} | {trans['kn']} ({trans['phonetic']})"
    return pretty(label)


def normalize_single_hand(pts: np.ndarray) -> np.ndarray:
    """
    Normalizes 21 3D hand landmarks for a single hand:
    1. Origin translated to wrist (landmark 0)
    2. Scale normalized by maximum Euclidean distance from wrist.
    """
    if pts is None or len(pts) != 21:
        return np.zeros(HAND_FEATURE_DIM, dtype=np.float32)

    pts = np.array(pts, dtype=np.float32)
    wrist = pts[0].copy()
    shifted = pts - wrist
    dists = np.linalg.norm(shifted, axis=1)
    max_d = np.max(dists)

    if max_d > 1e-6:
        normalized = shifted / max_d
    else:
        normalized = shifted

    return normalized.flatten().astype(np.float32)


def normalize_landmarks(multi_hand_landmarks, multi_handedness=None) -> np.ndarray:
    """
    Normalizes up to 2 hands into a unified 126-dimensional feature vector:
    Slot 0: Left Hand (63 features: 21 landmarks x [x, y, z])
    Slot 1: Right Hand (63 features: 21 landmarks x [x, y, z])

    If a hand is absent, its corresponding 63 features are zero-padded.
    """
    left_hand_pts = None
    right_hand_pts = None

    if multi_hand_landmarks is not None:
        # Check if single landmark list passed directly (e.g. in tests)
        if hasattr(multi_hand_landmarks, "landmark"):
            pts = np.array([[lm.x, lm.y, lm.z] for lm in multi_hand_landmarks.landmark], dtype=np.float32)
            return np.concatenate([normalize_single_hand(pts), np.zeros(HAND_FEATURE_DIM, dtype=np.float32)])
        elif isinstance(multi_hand_landmarks, np.ndarray) or (isinstance(multi_hand_landmarks, (list, tuple)) and len(multi_hand_landmarks) == 21 and not hasattr(multi_hand_landmarks[0], "landmark") and len(multi_hand_landmarks[0]) == 3):
            pts = np.array(multi_hand_landmarks, dtype=np.float32)
            return np.concatenate([normalize_single_hand(pts), np.zeros(HAND_FEATURE_DIM, dtype=np.float32)])

        # Multiple hands passed
        if len(multi_hand_landmarks) > 0:
            hands_with_label = []
            for i, hand_lm in enumerate(multi_hand_landmarks):
                pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_lm.landmark], dtype=np.float32) if hasattr(hand_lm, "landmark") else np.array(hand_lm, dtype=np.float32)
                
                label = None
                if multi_handedness and i < len(multi_handedness):
                    classification = multi_handedness[i].classification[0]
                    label = classification.label  # "Left" or "Right"
                hands_with_label.append((label, pts))

            # Assign to slots
            for label, pts in hands_with_label:
                if label == "Left" and left_hand_pts is None:
                    left_hand_pts = pts
                elif label == "Right" and right_hand_pts is None:
                    right_hand_pts = pts
                elif left_hand_pts is None:
                    left_hand_pts = pts
                elif right_hand_pts is None:
                    right_hand_pts = pts

    left_feats = normalize_single_hand(left_hand_pts)
    right_feats = normalize_single_hand(right_hand_pts)

    return np.concatenate([left_feats, right_feats]).astype(np.float32)


def make_hands(max_num_hands: int = 2, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
    """Initializes and returns a MediaPipe Hands solution instance supporting up to 2 hands."""
    return mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=max_num_hands,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence
    )


def extract(hands, frame_bgr):
    """
    Processes a BGR image frame and extracts normalized 2-hand landmarks (126 features).
    
    Returns:
        tuple (features, multi_hand_landmarks):
            features: np.ndarray of shape (126,) or None if no hand detected.
            multi_hand_landmarks: List of MediaPipe NormalizedLandmarkList or None.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None, None

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks and len(results.multi_hand_landmarks) > 0:
        features = normalize_landmarks(results.multi_hand_landmarks, results.multi_handedness)
        return features, results.multi_hand_landmarks

    return None, None


def draw_hand(frame_bgr, multi_hand_landmarks):
    """Draws hand skeletons and landmarks for all detected hands in-place with styled connections."""
    if multi_hand_landmarks:
        # Custom styling for neon green/cyan aesthetic
        landmark_style = mp.solutions.drawing_utils.DrawingSpec(color=(0, 255, 230), thickness=2, circle_radius=3)
        connection_style = mp.solutions.drawing_utils.DrawingSpec(color=(255, 120, 0), thickness=2)

        for hand_landmarks in multi_hand_landmarks:
            mp.solutions.drawing_utils.draw_landmarks(
                frame_bgr,
                hand_landmarks,
                mp.solutions.hands.HAND_CONNECTIONS,
                landmark_style,
                connection_style
            )


def open_camera(index: int = 0, width: int = 640, height: int = 480):
    """
    Opens the webcam using cv2.CAP_DSHOW (DirectShow) for Windows reliability,
    with automatic fallback to default backend.
    """
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera at index {index}. "
            "Please check if another application (Teams, Zoom, Camera app) is using the webcam, "
            "or try passing --camera 1."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    for _ in range(30):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            return cap
        time.sleep(0.05)

    # Fallback to default backend if DSHOW gave no frames
    cap.release()
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        for _ in range(30):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                return cap
            time.sleep(0.05)
        cap.release()

    raise RuntimeError(
        f"Camera at index {index} opened but produced no frames after 30 attempts. "
        "Close background apps holding camera locks or test with --camera 1."
    )


class SentenceBuilder:
    """
    Smoothing and temporal hysteresis state machine for isolated sign classification.
    
    Accepts a word when:
    - Same label dominates in >= need of the last window frames
    - Confidence is at or above min_conf (default 0.55 / 55%)
    
    Prevents duplicate repeats of the same word until hand is absent for reset_gap frames
    or an intervening different sign is committed.
    """
    def __init__(self, window: int = 10, need: int = 6, reset_gap: int = 10, min_conf: float = 0.55, cooldown: int = 0):
        self.window = window
        self.need = need
        self.reset_gap = reset_gap
        self.min_conf = min_conf
        self.cooldown_frames = cooldown
        self.cooldown = 0

        self.history = []          # List of (label, conf) or (None, 0.0)
        self.words = []            # Committed sentence words
        self.absent_count = 0      # Consecutive frames with no hand
        self.last_accepted = None  # Most recently committed word
        self.repeat_armed = True   # Can accept repeat if re-armed by gap

    def set_min_conf(self, val: float):
        """Dynamically adjust confidence threshold."""
        self.min_conf = max(0.30, min(0.95, round(val, 2)))

    def update(self, label: str | None, conf: float) -> str | None:
        """
        Feeds a single frame's prediction into the state machine.
        Returns newly accepted word if committed on this frame, else None.
        """
        if self.cooldown > 0:
            self.cooldown -= 1
            if label is None or conf < self.min_conf:
                self.absent_count += 1
                if self.absent_count >= self.reset_gap:
                    self.repeat_armed = True
            return None

        if label is None or conf < self.min_conf:
            self.history.append((None, 0.0))
            self.absent_count += 1
            if self.absent_count >= self.reset_gap:
                self.repeat_armed = True
        else:
            self.history.append((label, conf))
            self.absent_count = 0

        if len(self.history) > self.window:
            self.history.pop(0)

        # Count frequencies of valid labels in current window
        valid_labels = [lbl for lbl, c in self.history if lbl is not None and c >= self.min_conf]
        if not valid_labels:
            return None

        # Check most frequent label
        counts = {}
        for lbl in valid_labels:
            counts[lbl] = counts.get(lbl, 0) + 1

        top_label, top_count = max(counts.items(), key=lambda item: item[1])

        if top_count >= self.need:
            # Check if allowed to commit
            if top_label != self.last_accepted or self.repeat_armed:
                self.words.append(top_label)
                self.last_accepted = top_label
                self.repeat_armed = False
                self.history.clear()
                self.absent_count = 0
                self.cooldown = self.cooldown_frames
                return top_label

        return None

    def get_progress(self) -> tuple[str | None, float]:
        """Returns (current_candidate, progress_fraction 0.0 to 1.0) toward acceptance."""
        valid_labels = [lbl for lbl, c in self.history if lbl is not None and c >= self.min_conf]
        if not valid_labels:
            return None, 0.0

        counts = {}
        for lbl in valid_labels:
            counts[lbl] = counts.get(lbl, 0) + 1

        top_label, top_count = max(counts.items(), key=lambda item: item[1])
        return top_label, min(1.0, top_count / float(self.need))

    def clear(self):
        """Clears the accumulated sentence."""
        self.words.clear()
        self.last_accepted = None
        self.history.clear()
        self.absent_count = 0
        self.repeat_armed = True

    def backspace(self):
        """Removes the last committed word."""
        if self.words:
            self.words.pop()
            self.last_accepted = self.words[-1] if self.words else None

    def text(self) -> str:
        """Returns the full sentence in English formatted with spaces and capitalization."""
        if not self.words:
            return ""
        raw = " ".join(pretty(w) for w in self.words)
        return raw[0].upper() + raw[1:]

    def text_kannada(self) -> str:
        """Returns the accumulated sentence in Kannada script."""
        if not self.words:
            return ""
        kn_words = [get_kannada(w) or pretty(w) for w in self.words]
        return " ".join(kn_words)

    def text_phonetic(self) -> str:
        """Returns the accumulated sentence in Kannada phonetic transliteration."""
        if not self.words:
            return ""
        ph_words = [get_phonetic(w) or pretty(w) for w in self.words]
        return " ".join(ph_words)
