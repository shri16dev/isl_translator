"""
live_translate.py - Real-Time ISL 2-Hand Translation & Speech Synthesis Demo

Modern aesthetic cyber-HUD overlay:
- Real-time 2-hand MediaPipe tracking (cyan/orange skeletons)
- Glassmorphism dark translucent header & footer panels
- Top-3 prediction confidence ranking
- Active hands status indicator (1 Hand / 2 Hands)
- Smooth animated progress bar towards sign confirmation
- Non-blocking threaded text-to-speech
"""

import time
import queue
import threading
import argparse
import os
import cv2
import joblib
import numpy as np

from common import open_camera, make_hands, extract, draw_hand, SentenceBuilder, pretty


class Speaker:
    """Thread-safe background speech engine wrapper using pyttsx3."""
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.queue = queue.Queue()
        self.thread = None
        self.running = False

        if not self.enabled:
            return

        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 145)
            engine.stop()
            del engine

            self.running = True
            self.thread = threading.Thread(target=self._worker, daemon=True)
            self.thread.start()
        except Exception as e:
            print(f"[speech disabled] Could not initialize pyttsx3 TTS: {e}")
            self.enabled = False

    def _worker(self):
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 145)

            while self.running:
                try:
                    phrase = self.queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                if phrase is None:
                    break

                try:
                    engine.say(phrase)
                    engine.runAndWait()
                except Exception as e:
                    print(f"TTS utterance error: {e}")
                finally:
                    self.queue.task_done()
        except Exception as e:
            print(f"TTS worker thread error: {e}")

    def say(self, text: str):
        if self.enabled and self.running and text:
            self.queue.put(text)

    def stop(self):
        if self.running:
            self.running = False
            self.queue.put(None)
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=1.0)


def parse_args():
    parser = argparse.ArgumentParser(description="Live 2-hand ISL recognition to text and speech.")
    parser.add_argument("--model", default="model/isl_model.pkl", help="Path to trained model artifact")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--min-conf", type=float, default=0.55, help="Minimum prediction confidence threshold (default: 0.55)")
    parser.add_argument("--need", type=int, default=8, help="Frames needed within window to commit a word (default: 8)")
    parser.add_argument("--no-speech", action="store_true", help="Disable text-to-speech audio output")
    return parser.parse_args()


def load_model_artifact(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model artifact not found at '{model_path}'. "
            "Please train a model first using: python train_model.py"
        )

    data = joblib.load(model_path)
    if not isinstance(data, dict) or "model" not in data or "classes" not in data:
        raise ValueError("Invalid model artifact format.")

    return data["model"], data["classes"], data.get("model_name", "Classifier"), data.get("n_features", 126)


def draw_glass_rect(img, x, y, w, h, bg_color=(20, 22, 28), alpha=0.75, border_color=(70, 75, 90)):
    """Draws a modern translucent panel with subtle border."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), bg_color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    if border_color:
        cv2.rectangle(img, (x, y), (x + w, y + h), border_color, 1)


def main():
    args = parse_args()

    print(f"Loading 2-Hand model from {args.model}...")
    model, classes, model_name, n_features = load_model_artifact(args.model)
    print(f"Loaded {model_name} with {len(classes)} signs across {n_features} features.")

    cap = open_camera(args.camera, width=800, height=600)
    # 2-hand detection
    hands = make_hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    speaker = Speaker(enabled=not args.no_speech)
    builder = SentenceBuilder(window=12, need=args.need, reset_gap=10, min_conf=args.min_conf)

    prev_time = time.time()
    fps = 0.0

    print("\n--- Live Cyber-HUD Controls ---")
    print("  Q / Esc         : Quit")
    print("  C               : Clear sentence")
    print("  Backspace / Del : Delete last word")
    print("  S / Space       : Speak entire sentence aloud\n")

    consecutive_empty_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_empty_frames += 1
                if consecutive_empty_frames > 60:
                    raise RuntimeError("Lost connection to webcam.")
                continue
            consecutive_empty_frames = 0

            # Mirror flip
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # FPS calculation
            curr_time = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(curr_time - prev_time, 1e-5))
            prev_time = curr_time

            # Feature extraction (up to 2 hands)
            features, multi_lm = extract(hands, frame)
            pred_label = None
            pred_conf = 0.0
            top_3 = []
            num_hands_detected = len(multi_lm) if multi_lm else 0

            if features is not None:
                draw_hand(frame, multi_lm)
                # Model inference
                probs = model.predict_proba([features])[0]
                top_indices = np.argsort(probs)[::-1][:3]
                best_idx = int(top_indices[0])
                pred_conf = float(probs[best_idx])
                pred_label = classes[best_idx]
                top_3 = [(classes[i], float(probs[i])) for i in top_indices]

            # Update smoothing state machine
            newly_accepted = builder.update(pred_label, pred_conf)
            if newly_accepted:
                spoken_word = pretty(newly_accepted)
                print(f"[Accepted]: {spoken_word}")
                speaker.say(spoken_word)

            # ==================== MODERN CYBER-HUD RENDERING ====================
            # 1. TOP HEADER PANEL (Glassmorphism dark banner)
            draw_glass_rect(frame, 12, 12, w - 24, 88, bg_color=(15, 18, 24), alpha=0.82, border_color=(45, 55, 75))

            # Title & App Branding
            cv2.putText(frame, "SIGNSPEAK  |  ISL AI TRANSLATOR (2-HAND)", (26, 36),
                        cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 230, 255), 1, cv2.LINE_AA)

            # Primary Sign Label & Confidence
            cand_sign, prog_ratio = builder.get_progress()

            if features is not None and pred_label is not None:
                is_confident = pred_conf >= args.min_conf
                label_color = (0, 255, 140) if is_confident else (0, 190, 255)
                conf_pct = int(pred_conf * 100)
                display_label = f"{pretty(pred_label).upper()}  [{conf_pct}%]"
            else:
                label_color = (130, 140, 160)
                display_label = "READY  (SHOW SIGN WITH 1 OR 2 HANDS)"

            cv2.putText(frame, display_label, (26, 68),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85, label_color, 2, cv2.LINE_AA)

            # Modern Dynamic Progress Bar (Under primary sign)
            prog_bar_w = 260
            prog_bar_h = 7
            px = 26
            py = 80
            cv2.rectangle(frame, (px, py), (px + prog_bar_w, py + prog_bar_h), (40, 45, 55), -1)
            active_bar_w = int(prog_bar_w * prog_ratio)
            if active_bar_w > 0:
                cv2.rectangle(frame, (px, py), (px + active_bar_w, py + py + prog_bar_h - py), (0, 240, 120), -1)

            # Hands Detected Pill Badge (Top Right)
            hand_badge_x = w - 280
            hand_badge_color = (0, 220, 255) if num_hands_detected == 2 else ((0, 240, 120) if num_hands_detected == 1 else (100, 110, 125))
            hand_badge_text = f"TRACKING: {num_hands_detected} HAND{'S' if num_hands_detected != 1 else ''}"
            draw_glass_rect(frame, hand_badge_x, 22, 140, 28, bg_color=(25, 30, 42), alpha=0.9, border_color=hand_badge_color)
            cv2.putText(frame, hand_badge_text, (hand_badge_x + 10, 41),
                        cv2.FONT_HERSHEY_DUPLEX, 0.42, hand_badge_color, 1, cv2.LINE_AA)

            # FPS Badge
            draw_glass_rect(frame, w - 125, 22, 95, 28, bg_color=(25, 30, 42), alpha=0.9, border_color=(60, 70, 90))
            cv2.putText(frame, f"FPS: {fps:4.1f}", (w - 115, 41),
                        cv2.FONT_HERSHEY_DUPLEX, 0.42, (200, 210, 225), 1, cv2.LINE_AA)

            # 2. SIDE PANEL: TOP-3 PREDICTIONS (Right Side Card)
            if top_3:
                card_w = 190
                card_h = 88
                card_x = w - card_w - 12
                card_y = 110
                draw_glass_rect(frame, card_x, card_y, card_w, card_h, bg_color=(15, 18, 25), alpha=0.8, border_color=(45, 55, 75))
                cv2.putText(frame, "TOP PREDICTIONS", (card_x + 12, card_y + 18),
                            cv2.FONT_HERSHEY_DUPLEX, 0.42, (0, 200, 240), 1, cv2.LINE_AA)

                for rank, (cand, p_score) in enumerate(top_3):
                    row_y = card_y + 38 + (rank * 20)
                    pct = int(p_score * 100)
                    row_col = (0, 255, 140) if rank == 0 else (170, 180, 200)
                    cv2.putText(frame, f"{rank + 1}. {pretty(cand)[:10]}", (card_x + 12, row_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.46, row_col, 1, cv2.LINE_AA)
                    cv2.putText(frame, f"{pct}%", (card_x + card_w - 45, row_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 230, 240), 1, cv2.LINE_AA)

            # 3. BOTTOM PANEL: ACCUMULATED SENTENCE & HELP CONTROLS
            bottom_h = 105
            draw_glass_rect(frame, 12, h - bottom_h - 12, w - 24, bottom_h, bg_color=(14, 16, 22), alpha=0.88, border_color=(45, 55, 75))

            # Header of sentence
            cv2.putText(frame, "TRANSLATED SENTENCE:", (28, h - bottom_h + 12),
                        cv2.FONT_HERSHEY_DUPLEX, 0.45, (0, 220, 255), 1, cv2.LINE_AA)

            # Sentence text display
            sentence_txt = builder.text()
            display_sent = sentence_txt if sentence_txt else "Signs you perform will assemble here..."
            sent_color = (255, 255, 255) if sentence_txt else (120, 130, 145)

            if len(display_sent) > 55:
                display_sent = "..." + display_sent[-52:]

            cv2.putText(frame, display_sent, (28, h - bottom_h + 46),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85, sent_color, 2, cv2.LINE_AA)

            # Key Shortcuts Guidance
            shortcut_y = h - 22
            cv2.putText(frame, "[SPACE/S] Speak All   |   [BACKSPACE] Undo Word   |   [C] Clear   |   [Q/ESC] Quit",
                        (28, shortcut_y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (140, 155, 175), 1, cv2.LINE_AA)

            cv2.imshow("SignSpeak - Real-Time ISL Translator", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), 27):
                break
            elif key == ord('c'):
                builder.clear()
            elif key in (8, 127, 255):  # Backspace
                builder.backspace()
            elif key in (ord('s'), ord(' ')):  # Speak
                full_sent = builder.text()
                if full_sent:
                    speaker.say(full_sent)

    finally:
        speaker.stop()
        cap.release()
        cv2.destroyAllWindows()
        print("SignSpeak closed.")


if __name__ == "__main__":
    main()
