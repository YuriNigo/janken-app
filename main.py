import random
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import flet as ft
import mediapipe as mp
import miniaudio
import pygame
from gtts import gTTS
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).parent
MEDIA_DIR = BASE_DIR / "media"
MODEL_PATH = MEDIA_DIR / "hand_landmarker.task"

HANDS = ["グー", "チョキ", "パー"]
EMOJI = {"グー": "✊", "チョキ": "✌️", "パー": "✋"}
BEATS = {"グー": "チョキ", "チョキ": "パー", "パー": "グー"}

VOICES = {
    "pon": "じゃんけん、ぽん！",
    "aiko": "あいこでしょ！",
    "win": "あなたの勝ち！",
    "lose": "あなたの負け！",
}


def ensure_voices():
    """音声ライブラリ（gTTS）でWAVファイルを作成する。"""
    MEDIA_DIR.mkdir(exist_ok=True)
    for name, text in VOICES.items():
        wav_path = MEDIA_DIR / f"{name}.wav"
        if wav_path.exists():
            continue
        mp3_path = MEDIA_DIR / f"{name}.mp3"
        gTTS(text=text, lang="ja").save(str(mp3_path))
        decoded = miniaudio.decode_file(str(mp3_path))
        miniaudio.wav_write_file(str(wav_path), decoded)
        mp3_path.unlink()


def play_voice(name):
    """作成したWAVファイルを再生する。"""
    wav_path = MEDIA_DIR / f"{name}.wav"
    if sys.platform == "darwin":
        subprocess.run(["afplay", str(wav_path)], check=False)
        return
    if not pygame.mixer.get_init():
        pygame.mixer.init()
    sound = pygame.mixer.Sound(str(wav_path))
    sound.play()
    while pygame.mixer.get_busy():
        time.sleep(0.05)


_detector = None


def get_detector():
    global _detector
    if _detector is None:
        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
        )
        _detector = vision.HandLandmarker.create_from_options(options)
    return _detector


def classify_hand(landmarks):
    """指が伸びている本数からグー・チョキ・パーを判定する。"""
    extended = 0
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if landmarks[tip].y < landmarks[pip].y - 0.02:
            extended += 1
    if extended == 0:
        return "グー"
    if extended == 2:
        return "チョキ"
    if extended >= 4:
        return "パー"
    return None


def capture_hand():
    """カメラで手を撮影し、2秒間の多数決で手を決める。"""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("カメラを開けませんでした")
    detector = get_detector()
    votes = Counter()
    try:
        for _ in range(10):
            cap.read()
        end = time.time() + 2.0
        while time.time() < end:
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(image)
            if result.hand_landmarks:
                hand = classify_hand(result.hand_landmarks[0])
                if hand:
                    votes[hand] += 1
    finally:
        cap.release()
    if not votes:
        return None
    return votes.most_common(1)[0][0]


def main(page: ft.Page):
    page.title = "じゃんけんアプリ"
    page.horizontal_alignment = ft.CrossAxisAlignment.CENTER

    state = {"wins": 0, "losses": 0, "streak": 0, "draws": 0, "history": []}

    title = ft.Text("✊✌️✋ じゃんけんアプリ", size=32, weight=ft.FontWeight.BOLD)
    status = ft.Text("スタートを押して、カメラに手を出してね", size=18)
    hands_text = ft.Text("あなた ❔  VS  ❔ PC", size=40)
    score_text = ft.Text("勝ち 0 / 負け 0 / 連勝 0 / あいこ合計 0", size=16)
    history_text = ft.Text("", size=14)
    confetti = ft.Text("", size=28)

    def refresh():
        score_text.value = (
            f"勝ち {state['wins']} / 負け {state['losses']} / "
            f"連勝 {state['streak']} / あいこ合計 {state['draws']}"
        )
        history_text.value = "履歴: " + "　".join(state["history"][-5:])
        page.update()

    def run_game():
        try:
            status.value = "音声を用意しています…"
            page.update()
            ensure_voices()
            draw_count = 0
            while True:
                confetti.value = ""
                status.value = "カメラに手を出してね！"
                hands_text.value = "あなた ❔  VS  ❔ PC"
                page.update()
                play_voice("pon" if draw_count == 0 else "aiko")
                user_hand = capture_hand()
                if user_hand is None:
                    status.value = "手を認識できなかったよ。もう一度スタートしてね"
                    page.update()
                    return
                pc_hand = random.choice(HANDS)
                hands_text.value = (
                    f"あなた {EMOJI[user_hand]}  VS  {EMOJI[pc_hand]} PC"
                )
                if user_hand == pc_hand:
                    draw_count += 1
                    state["draws"] += 1
                    status.value = f"あいこ！（{draw_count}回目）もう一回！"
                    refresh()
                    continue
                if BEATS[user_hand] == pc_hand:
                    state["wins"] += 1
                    state["streak"] += 1
                    state["history"].append(f"{EMOJI[user_hand]}勝ち")
                    status.value = "あなたの勝ち！🎉"
                    confetti.value = "🎉🎊✨🎉🎊✨🎉"
                    refresh()
                    play_voice("win")
                else:
                    state["losses"] += 1
                    state["streak"] = 0
                    state["history"].append(f"{EMOJI[user_hand]}負け")
                    status.value = "あなたの負け…次は勝とう！"
                    refresh()
                    play_voice("lose")
                return
        except Exception as error:
            status.value = f"エラー: {error}"
            page.update()
        finally:
            start_button.disabled = False
            page.update()

    def start_click(e):
        start_button.disabled = True
        page.update()
        threading.Thread(target=run_game, daemon=True).start()

    start_button = ft.Button(content="スタート", on_click=start_click)

    page.add(
        title,
        status,
        hands_text,
        confetti,
        start_button,
        score_text,
        history_text,
    )


if __name__ == "__main__":
    ft.run(main)