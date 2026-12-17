"""
live_translate.py - Real-Time ISL 2-Hand Multilingual (English + Kannada) Translation & Speech HUD

Key Features:
- Real-time 2-hand MediaPipe tracking with neon cyan/orange skeletons
- Multilingual ISL Translation: ISL -> English -> Kannada (ಕನ್ನಡ Script + Phonetics)
- Fast sub-region Unicode rendering supporting authentic Kannada Indic fonts (Nirmala UI)
- Adjustable threshold (default 55% / 0.55) with live [-] and [+] keys
- Optimal Setup Guidance card (Distance, 720p 30fps, Lighting, 0 kbps Offline net)
- Dedicated [SPACE / S] instant speech trigger with visual audio feedback badge
- Language Mode toggle [L]: Dual (English + Kannada) / Kannada Only / English Only
- Windows COM-safe background text-to-speech engine
"""

import time
import queue
import threading
import argparse
import os
import ctypes
from ctypes import wintypes
import cv2
import joblib
import numpy as np

from common import (
    open_camera,
    make_hands,
    extract,
    draw_hand,
    SentenceBuilder,
    pretty,
    get_kannada,
    get_phonetic,
    translate_dual,
)


# ==================== WINDOWS INDIC / KANNADA UNICODE RENDERER ====================
class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", _BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


class UnicodeRenderer:
    """
    Renders properly shaped Kannada Unicode script and English text onto OpenCV BGR frames.
    Uses native Windows GDI (Uniscribe/Nirmala UI) for complex Indic shaping without dotted circles,
    with automatic PIL fallback on non-Windows platforms.
    """
    def __init__(self, max_w: int = 960, max_h: int = 120):
        self.font_cache = {}
        self.use_gdi = False
        self.max_w = max_w
        self.max_h = max_h

        if os.name == "nt":
            try:
                self.gdi32 = ctypes.windll.gdi32
                self.user32 = ctypes.windll.user32
                self.hdc_screen = self.user32.GetDC(0)
                self.hdc_mem = self.gdi32.CreateCompatibleDC(self.hdc_screen)

                bmi = _BITMAPINFO()
                bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
                bmi.bmiHeader.biWidth = max_w
                bmi.bmiHeader.biHeight = -max_h  # Top-down DIB
                bmi.bmiHeader.biPlanes = 1
                bmi.bmiHeader.biBitCount = 32
                bmi.bmiHeader.biCompression = 0  # BI_RGB

                bits = ctypes.c_void_p()
                self.hbmp = self.gdi32.CreateDIBSection(
                    self.hdc_mem, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0
                )
                self.old_bmp = self.gdi32.SelectObject(self.hdc_mem, self.hbmp)
                buf = (ctypes.c_ubyte * (max_w * max_h * 4)).from_address(bits.value)
                self.dib_arr = np.ctypeslib.as_array(buf).reshape((max_h, max_w, 4))
                self.gdi32.SetBkMode(self.hdc_mem, 1)  # TRANSPARENT
                self.use_gdi = True
            except Exception:
                self.use_gdi = False

        # Fallback PIL font setup
        font_candidates = [
            r"C:\Windows\Fonts\Nirmala.ttc",
            r"C:\Windows\Fonts\NirmalaB.ttf",
            r"C:\Windows\Fonts\tunga.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
        self.font_path = next((fc for fc in font_candidates if os.path.exists(fc)), None)

    def _get_gdi_font(self, size: int):
        if size not in self.font_cache:
            # ANTIALIASED_QUALITY = 4, FW_SEMIBOLD = 600
            self.font_cache[size] = self.gdi32.CreateFontW(
                -size, 0, 0, 0, 600, 0, 0, 0, 1, 0, 0, 4, 0, "Nirmala UI"
            )
        return self.font_cache[size]

    def get_font(self, size: int):
        key = ("pil", size)
        if key not in self.font_cache:
            try:
                from PIL import ImageFont
                if self.font_path:
                    self.font_cache[key] = ImageFont.truetype(self.font_path, size)
                else:
                    self.font_cache[key] = ImageFont.load_default()
            except Exception:
                from PIL import ImageFont
                self.font_cache[key] = ImageFont.load_default()
        return self.font_cache[key]

    def draw_text(
        self,
        img_bgr: np.ndarray,
        text: str,
        pos: tuple[int, int],
        size: int = 22,
        color_bgr: tuple[int, int, int] = (255, 255, 255),
    ):
        """Draws properly shaped Unicode strings (including Kannada) directly onto BGR frames."""
        if not text:
            return

        if self.use_gdi:
            try:
                x, y = int(pos[0]), int(pos[1])
                img_h, img_w = img_bgr.shape[:2]
                if x >= img_w or y >= img_h:
                    return

                hfont = self._get_gdi_font(size)
                old_font = self.gdi32.SelectObject(self.hdc_mem, hfont)

                calc_rect = wintypes.RECT(0, 0, min(self.max_w, max(1, img_w - max(0, x))), self.max_h)
                self.user32.DrawTextW(
                    self.hdc_mem, text, len(text), ctypes.byref(calc_rect), 0x400 | 0x20 | 0x800
                )

                tw = min(self.max_w, max(1, calc_rect.right + 6))
                th = min(self.max_h, max(1, calc_rect.bottom + 4))

                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(img_w, x + tw)
                y2 = min(img_h, y + th)
                rw, rh = x2 - x1, y2 - y1
                if rw <= 0 or rh <= 0:
                    self.gdi32.SelectObject(self.hdc_mem, old_font)
                    return

                self.dib_arr[:rh, :rw, :3] = img_bgr[y1:y2, x1:x2]
                self.dib_arr[:rh, :rw, 3] = 255

                b, g, r = color_bgr
                colorref = (int(b) << 16) | (int(g) << 8) | int(r)
                self.gdi32.SetTextColor(self.hdc_mem, colorref)

                draw_rect = wintypes.RECT(x - x1, y - y1, rw, rh)
                self.user32.DrawTextW(self.hdc_mem, text, len(text), ctypes.byref(draw_rect), 0x20 | 0x800)

                img_bgr[y1:y2, x1:x2] = self.dib_arr[:rh, :rw, :3]
                self.gdi32.SelectObject(self.hdc_mem, old_font)
                return
            except Exception:
                pass

        try:
            from PIL import Image, ImageDraw
            f = self.get_font(size)
            bbox = f.getbbox(text)
            x, y = pos
            x1 = max(0, x + bbox[0] - 2)
            y1 = max(0, y + bbox[1] - 2)
            x2 = min(img_bgr.shape[1], x + bbox[2] + 6)
            y2 = min(img_bgr.shape[0], y + bbox[3] + 6)

            if x2 <= x1 or y2 <= y1:
                return

            sub = img_bgr[y1:y2, x1:x2]
            pil_img = Image.fromarray(cv2.cvtColor(sub, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            draw.text((x - x1, y - y1), text, font=f, fill=(color_bgr[2], color_bgr[1], color_bgr[0]))
            img_bgr[y1:y2, x1:x2] = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            cv2.putText(img_bgr, text, pos, cv2.FONT_HERSHEY_DUPLEX, 0.6, color_bgr, 1, cv2.LINE_AA)

    def close(self):
        if self.use_gdi:
            try:
                for k, v in list(self.font_cache.items()):
                    if isinstance(k, int):
                        self.gdi32.DeleteObject(v)
                self.gdi32.SelectObject(self.hdc_mem, self.old_bmp)
                self.gdi32.DeleteObject(self.hbmp)
                self.gdi32.DeleteDC(self.hdc_mem)
                self.user32.ReleaseDC(0, self.hdc_screen)
            except Exception:
                pass
            self.use_gdi = False


# ==================== ROBUST THREADED TEXT-TO-SPEECH ====================
class Speaker:
    """Thread-safe background speech engine with debouncing to prevent multiple repeat utterances."""
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.queue = queue.Queue(maxsize=2)
        self.thread = None
        self.running = False
        self.last_spoken_text = ""
        self.last_spoken_time = 0.0
        self.lock = threading.Lock()

        if not self.enabled:
            return

        self.running = True
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def _worker(self):
        try:
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:
                pass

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
            self.enabled = False
        finally:
            try:
                import pythoncom
                pythoncom.CoUninitialize()
            except Exception:
                pass

    def say(self, text: str, force: bool = False):
        """Speaks the text exactly once. Drops duplicate or queued repeat requests."""
        if not (self.enabled and self.running and text):
            return

        now = time.time()
        with self.lock:
            # Debounce: Do not speak the same text again within 2.5 seconds unless forced (Space/S key)
            cleaned = text.strip().lower()
            if not force and cleaned == self.last_spoken_text and (now - self.last_spoken_time) < 2.5:
                return

            self.last_spoken_text = cleaned
            self.last_spoken_time = now

            # Drain any stale queued utterances so it never plays multiple times
            while not self.queue.empty():
                try:
                    self.queue.get_nowait()
                    self.queue.task_done()
                except (queue.Empty, ValueError):
                    break

            print(f"[TTS Audio (1x)]: {text}")
            self.queue.put(text)

    def stop(self):
        if self.running:
            self.running = False
            self.queue.put(None)
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=1.0)


def parse_args():
    parser = argparse.ArgumentParser(description="Live 2-hand ISL recognition with English + Kannada translation.")
    parser.add_argument("--model", default="model/isl_model.pkl", help="Path to trained model artifact")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--min-conf", type=float, default=0.55, help="Minimum prediction confidence threshold (default: 0.55 / 55%%)")
    parser.add_argument("--need", type=int, default=6, help="Frames needed within window to commit a word (default: 6)")
    parser.add_argument("--no-speech", action="store_true", help="Disable text-to-speech audio output")
    parser.add_argument("--guide", action="store_true", help="Show setup recommendations card by default on startup")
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
    hands = make_hands(max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5)
    speaker = Speaker(enabled=not args.no_speech)
    builder = SentenceBuilder(window=10, need=args.need, reset_gap=12, min_conf=args.min_conf, cooldown=15)
    renderer = UnicodeRenderer()

    prev_time = time.time()
    fps = 0.0

    # User state
    lang_mode = "dual"  # "dual", "kannada", "english"
    show_setup_guide = args.guide

    # Toast / feedback badges
    toast_text = ""
    toast_expiry = 0.0
    audio_badge_text = ""
    audio_badge_expiry = 0.0

    print("\n=================== SignSpeak Controls ===================")
    print("  Q / Esc         : Quit")
    print("  SPACE / S       : Speak active sign or sentence aloud")
    print("  H               : Toggle Optimal Setup Recommendations card")
    print("  L               : Cycle Language: Dual (EN+KN) / Kannada / English")
    print("  - / [           : Decrease confidence threshold (more sensitive)")
    print("  + / ]           : Increase confidence threshold (more strict)")
    print("  Backspace / Del : Undo last committed sign")
    print("  C               : Clear accumulated sentence")
    print("==========================================================\n")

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
                en_word = pretty(newly_accepted)
                kn_word = get_kannada(newly_accepted)
                phon_word = get_phonetic(newly_accepted)
                print(f"[Auto Accepted (1x)]: {en_word} | {kn_word} ({phon_word})")
                
                # Speak cleanly exactly once (single word)
                speech_text = phon_word if (lang_mode == "kannada" and phon_word) else en_word
                speaker.say(speech_text, force=False)
                audio_badge_text = f"AUDIO: {en_word.upper()} | {kn_word}"
                audio_badge_expiry = time.time() + 1.8

            # ==================== MODERN CYBER-HUD RENDERING ====================
            # 1. TOP HEADER PANEL (Glassmorphism dark banner)
            header_h = 92
            draw_glass_rect(frame, 12, 10, w - 24, header_h, bg_color=(15, 18, 24), alpha=0.85, border_color=(45, 55, 75))

            # Title & App Branding
            cv2.putText(frame, "SIGNSPEAK  |  ISL TRANSLATOR (ENGLISH + KANNADA)", (26, 32),
                        cv2.FONT_HERSHEY_DUPLEX, 0.50, (0, 230, 255), 1, cv2.LINE_AA)

            # Primary Sign Label & Confidence
            cand_sign, prog_ratio = builder.get_progress()

            if features is not None and pred_label is not None:
                is_confident = pred_conf >= builder.min_conf
                label_color = (0, 255, 140) if is_confident else (0, 190, 255)
                conf_pct = int(pred_conf * 100)
                en_name = pretty(pred_label).upper()
                kn_name = get_kannada(pred_label)
                phon_name = get_phonetic(pred_label)

                if lang_mode == "dual":
                    display_label = f"{en_name}  |  {kn_name} [{phon_name}]  ({conf_pct}%)"
                elif lang_mode == "kannada":
                    display_label = f"{kn_name}  [{phon_name}]  ({conf_pct}%)"
                else:
                    display_label = f"{en_name}  ({conf_pct}%)"
            else:
                label_color = (130, 140, 160)
                if lang_mode == "dual":
                    display_label = "READY  |  ತಯಾರಾಗಿದೆ  (SHOW SIGN WITH 1 OR 2 HANDS)"
                elif lang_mode == "kannada":
                    display_label = "ತಯಾರಾಗಿದೆ  (1 ಅಥವಾ 2 ಕೈಗಳನ್ನು ತೋರಿಸಿ)"
                else:
                    display_label = "READY  (SHOW SIGN WITH 1 OR 2 HANDS)"

            # Draw primary label with Kannada Unicode support
            renderer.draw_text(frame, display_label, (26, 44), size=23, color_bgr=label_color)

            # Dynamic Progress Bar (Under primary sign)
            prog_bar_w = 260
            prog_bar_h = 6
            px = 26
            py = 86
            cv2.rectangle(frame, (px, py), (px + prog_bar_w, py + prog_bar_h), (40, 45, 55), -1)
            active_bar_w = int(prog_bar_w * prog_ratio)
            if active_bar_w > 0:
                cv2.rectangle(frame, (px, py), (px + active_bar_w, py + prog_bar_h), (0, 240, 120), -1)

            # Badges Row (Top Right)
            # Tracking Pill Badge
            hand_badge_w = 115
            hand_badge_x = w - 400
            hand_badge_color = (0, 220, 255) if num_hands_detected == 2 else ((0, 240, 120) if num_hands_detected == 1 else (100, 110, 125))
            hand_badge_text = f"TRACK: {num_hands_detected} HAND{'S' if num_hands_detected != 1 else ''}"
            draw_glass_rect(frame, hand_badge_x, 18, hand_badge_w, 26, bg_color=(25, 30, 42), alpha=0.9, border_color=hand_badge_color)
            cv2.putText(frame, hand_badge_text, (hand_badge_x + 8, 35),
                        cv2.FONT_HERSHEY_DUPLEX, 0.38, hand_badge_color, 1, cv2.LINE_AA)

            # Threshold Pill Badge
            thresh_w = 100
            thresh_x = w - 275
            thresh_text = f"THRESH: {int(builder.min_conf * 100)}%"
            draw_glass_rect(frame, thresh_x, 18, thresh_w, 26, bg_color=(25, 30, 42), alpha=0.9, border_color=(65, 80, 105))
            cv2.putText(frame, thresh_text, (thresh_x + 8, 35),
                        cv2.FONT_HERSHEY_DUPLEX, 0.38, (0, 230, 255), 1, cv2.LINE_AA)

            # Lang Mode Badge
            lang_w = 85
            lang_x = w - 165
            lang_text = f"LANG: {lang_mode.upper()[:4]}"
            draw_glass_rect(frame, lang_x, 18, lang_w, 26, bg_color=(25, 30, 42), alpha=0.9, border_color=(65, 80, 105))
            cv2.putText(frame, lang_text, (lang_x + 8, 35),
                        cv2.FONT_HERSHEY_DUPLEX, 0.38, (240, 220, 100), 1, cv2.LINE_AA)

            # FPS Badge
            fps_w = 68
            fps_x = w - 74
            draw_glass_rect(frame, fps_x, 18, fps_w, 26, bg_color=(25, 30, 42), alpha=0.9, border_color=(60, 70, 90))
            cv2.putText(frame, f"{fps:4.1f}", (fps_x + 8, 35),
                        cv2.FONT_HERSHEY_DUPLEX, 0.40, (200, 210, 225), 1, cv2.LINE_AA)

            # Setup Quick-Info Strip under badges
            cv2.putText(frame, "BEST SETUP: Dist 0.8-1.5m | 720p 30FPS | Front Light | Net 0 kbps [H: Help]",
                        (px + prog_bar_w + 18, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (135, 155, 180), 1, cv2.LINE_AA)

            # 2. SIDE PANEL: TOP-3 PREDICTIONS (Right Side Card)
            card_w = 250
            if top_3:
                card_h = 92
                card_x = w - card_w - 12
                card_y = 112
                draw_glass_rect(frame, card_x, card_y, card_w, card_h, bg_color=(15, 18, 25), alpha=0.82, border_color=(45, 55, 75))
                cv2.putText(frame, "TOP PREDICTIONS", (card_x + 10, card_y + 16),
                            cv2.FONT_HERSHEY_DUPLEX, 0.40, (0, 200, 240), 1, cv2.LINE_AA)

                for rank, (cand, p_score) in enumerate(top_3):
                    row_y = card_y + 36 + (rank * 20)
                    pct = int(p_score * 100)
                    row_col = (0, 255, 140) if rank == 0 else (170, 180, 200)
                    kn_short = get_kannada(cand)
                    if len(kn_short) > 8:
                        kn_short = kn_short[:7] + "."
                    cand_text = f"{rank + 1}. {pretty(cand)[:8]} / {kn_short}"
                    renderer.draw_text(frame, cand_text, (card_x + 10, row_y - 12), size=15, color_bgr=row_col)
                    cv2.putText(frame, f"{pct}%", (card_x + card_w - 40, row_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 230, 240), 1, cv2.LINE_AA)

            # 3. BOTTOM PANEL: ACCUMULATED SENTENCE & MULTILINGUAL OUTPUT
            bottom_h = 120
            draw_glass_rect(frame, 12, h - bottom_h - 10, w - 24, bottom_h, bg_color=(14, 16, 22), alpha=0.90, border_color=(45, 55, 75))

            # Header of sentence
            renderer.draw_text(frame, "ACCUMULATED SENTENCE  |  ಅನುವಾದಿತ ವಾಕ್ಯ:", (28, h - bottom_h - 3),
                               size=16, color_bgr=(0, 220, 255))

            # English Sentence
            sentence_en = builder.text()
            display_en = f"EN : {sentence_en}" if sentence_en else "EN : [Signs performed will accumulate here...]"
            color_en = (255, 255, 255) if sentence_en else (120, 130, 145)
            if len(display_en) > 60:
                display_en = "EN : ..." + display_en[-54:]
            cv2.putText(frame, display_en, (28, h - bottom_h + 38),
                        cv2.FONT_HERSHEY_DUPLEX, 0.65, color_en, 1, cv2.LINE_AA)

            # Kannada Sentence
            sentence_kn = builder.text_kannada()
            sentence_phon = builder.text_phonetic()
            if sentence_kn:
                display_kn = f"KN : {sentence_kn}   ({sentence_phon})"
                if len(display_kn) > 64:
                    kn_trunc = sentence_kn[-36:]
                    display_kn = f"KN : ...{kn_trunc}"
            else:
                display_kn = "KN : [ಚಿಹ್ನೆಗಳು ಇಲ್ಲಿ ಕನ್ನಡದಲ್ಲಿ ಅನುವಾದಗೊಳ್ಳುತ್ತವೆ...]"
            color_kn = (0, 240, 140) if sentence_kn else (105, 115, 130)
            renderer.draw_text(frame, display_kn, (28, h - bottom_h + 50), size=20, color_bgr=color_kn)

            # Key Shortcuts Guidance
            shortcut_y = h - 18
            cv2.putText(frame, "[SPACE/S] Speak   |   [H] Setup Specs   |   [L] Language   |   [-/+] Thresh   |   [BKSP] Undo   |   [C] Clear   |   [Q] Quit",
                        (28, shortcut_y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 155, 175), 1, cv2.LINE_AA)

            # 4. OPTIMAL SETUP RECOMMENDATIONS CARD (Overlay when show_setup_guide is active)
            if show_setup_guide:
                guide_w = min(680, w - 40)
                guide_h = 240
                gx = (w - guide_w) // 2
                gy = (h - guide_h) // 2 - 10
                draw_glass_rect(frame, gx, gy, guide_w, guide_h, bg_color=(10, 14, 20), alpha=0.95, border_color=(0, 220, 255))

                cv2.putText(frame, "RECOMMENDED OPTIMAL SETUP CONDITIONS  [Press H to Close]",
                            (gx + 20, gy + 30), cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 240, 255), 1, cv2.LINE_AA)

                specs = [
                    ("Distance from Camera", "0.8m - 1.5m  (Keep upper chest & both hands in frame)"),
                    ("Camera Quality", "720p HD @ 30+ FPS  (Standard laptop or USB webcam)"),
                    ("Lighting Setup", "Bright front-facing ambient light  (Avoid strong backlighting)"),
                    ("Internet Bandwidth", "0 kbps  (100% Offline Edge CPU Inference, Zero Latency)"),
                    ("Hand Placement", "Hold sign steady for ~0.2s (6 frames) for auto-speech trigger"),
                    ("Multilingual Translation", "English + Kannada Script & Phonetics  (Press L to cycle modes)"),
                ]

                for idx, (label, val) in enumerate(specs):
                    row_y = gy + 65 + (idx * 26)
                    cv2.putText(frame, f"- {label:<22}: ", (gx + 20, row_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 140), 1, cv2.LINE_AA)
                    cv2.putText(frame, val, (gx + 225, row_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (225, 230, 240), 1, cv2.LINE_AA)

            # 5. AUDIO FEEDBACK BADGE / NOTIFICATION
            if time.time() < audio_badge_expiry and audio_badge_text:
                badge_w = 340
                badge_h = 32
                avail_w = w - card_w - 24 if top_3 else w - 24
                bx = max(12, (avail_w - badge_w) // 2 + 12)
                by = 108
                draw_glass_rect(frame, bx, by, badge_w, badge_h, bg_color=(20, 35, 25), alpha=0.92, border_color=(0, 255, 140))
                renderer.draw_text(frame, f"[SPEECH]: {audio_badge_text[:38]}", (bx + 14, by + 6),
                                   size=16, color_bgr=(0, 255, 140))

            if time.time() < toast_expiry and toast_text:
                cv2.putText(frame, toast_text, (28, 125), cv2.FONT_HERSHEY_DUPLEX, 0.50, (0, 230, 255), 1, cv2.LINE_AA)

            cv2.imshow("SignSpeak - Real-Time ISL Translator (English + Kannada)", frame)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord('q'), ord('Q'), 27):
                break
            elif key in (ord('c'), ord('C')):
                builder.clear()
                toast_text = "Sentence cleared"
                toast_expiry = time.time() + 1.2
            elif key in (8, 127, 255):  # Backspace
                builder.backspace()
                toast_text = "Last sign removed"
                toast_expiry = time.time() + 1.2
            elif key in (ord('h'), ord('H')):
                show_setup_guide = not show_setup_guide
            elif key in (ord('l'), ord('L')):
                modes = ["dual", "kannada", "english"]
                curr_idx = modes.index(lang_mode)
                lang_mode = modes[(curr_idx + 1) % len(modes)]
                toast_text = f"Language Mode: {lang_mode.upper()}"
                toast_expiry = time.time() + 1.5
            elif key in (ord('-'), ord('[')):
                new_conf = max(0.35, builder.min_conf - 0.05)
                builder.set_min_conf(new_conf)
                toast_text = f"Threshold: {int(builder.min_conf * 100)}%"
                toast_expiry = time.time() + 1.5
            elif key in (ord('+'), ord('='), ord(']')):
                new_conf = min(0.95, builder.min_conf + 0.05)
                builder.set_min_conf(new_conf)
                toast_text = f"Threshold: {int(builder.min_conf * 100)}%"
                toast_expiry = time.time() + 1.5
            elif key in (ord('s'), ord('S'), ord(' '), 32):  # Space or S
                sentence_en = builder.text()
                sentence_phon = builder.text_phonetic()
                active_en = pretty(pred_label) if pred_label else ""
                active_phon = get_phonetic(pred_label) if pred_label else ""
                active_kn = get_kannada(pred_label) if pred_label else ""

                if sentence_en:
                    speech_to_say = sentence_en
                    badge_info = sentence_en
                    print(f"[Key SPACE/S]: Speaking sentence -> {speech_to_say}")
                elif active_en:
                    speech_to_say = active_en
                    badge_info = f"{active_en} | {active_kn}"
                    print(f"[Key SPACE/S]: Speaking active sign -> {speech_to_say}")
                else:
                    speech_to_say = "Ready"
                    badge_info = "Ready"
                    print("[Key SPACE/S]: No sign detected yet.")

                speaker.say(speech_to_say, force=True)
                audio_badge_text = f"AUDIO: {badge_info.upper()}"
                audio_badge_expiry = time.time() + 2.0

    finally:
        speaker.stop()
        renderer.close()
        cap.release()
        cv2.destroyAllWindows()
        print("SignSpeak closed.")


if __name__ == "__main__":
    main()
