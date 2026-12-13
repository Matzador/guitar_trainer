"""
Gitarren-Notentrainer mit Stimmgerät
====================================
Zeigt zufällige Noten an, die auf der Gitarre gespielt werden sollen.
Die gespielte Note wird über einen wählbaren Audio-Eingang erkannt (YIN-Pitch-Detection).
Enthält ein chromatisches Stimmgerät mit verschiedenen Stimmungen.
"""
import bisect
import ctypes
import json
import math
import os
import queue
import random
import struct
import sys
import threading
import time
from collections import deque

# ASIO-Unterstützung von PortAudio aktivieren (muss vor dem Import passieren)
os.environ.setdefault("SD_ENABLE_ASIO", "1")

import tkinter as tk
from tkinter import ttk

import numpy as np
import sounddevice as sd

APP_NAME = "Gitarren Notentrainer"
CONFIG_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "GitarrenNotentrainer")
CONFIG_FILE = os.path.join(CONFIG_DIR, "settings.json")

# ----------------------------------------------------------------------------------------------
# Farben
# ----------------------------------------------------------------------------------------------
BG = "#1d1f24"
PANEL = "#272a31"
PANEL2 = "#30343c"
BORDER = "#3a3e48"
FG = "#ecedf0"
MUTED = "#9aa0ab"
ACCENT = "#4f8cff"
GREEN = "#2ecc71"
YELLOW = "#f1c40f"
ORANGE = "#ff9f43"
RED = "#ff5c5c"

# ----------------------------------------------------------------------------------------------
# Musiktheorie
# ----------------------------------------------------------------------------------------------
NAMES = {
    ("international", "sharp"): ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"],
    ("international", "flat"): ["C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B"],
    ("deutsch", "sharp"): ["C", "Cis", "D", "Dis", "E", "F", "Fis", "G", "Gis", "A", "Ais", "H"],
    ("deutsch", "flat"): ["C", "Des", "D", "Es", "E", "F", "Ges", "G", "As", "A", "B", "H"],
}
# (Stammton-Index C=0..B=6, Vorzeichen -1/0/+1)
SPELL = {
    "sharp": [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (3, 0), (3, 1), (4, 0), (4, 1), (5, 0), (5, 1), (6, 0)],
    "flat": [(0, 0), (1, -1), (1, 0), (2, -1), (2, 0), (3, 0), (4, -1), (4, 0), (5, -1), (5, 0), (6, -1), (6, 0)],
}
BLACK_KEYS = {1, 3, 6, 8, 10}

TUNINGS = {
    "Standard (E A D G B E)": [40, 45, 50, 55, 59, 64],
    "Drop D (D A D G B E)": [38, 45, 50, 55, 59, 64],
    "Halbton tiefer (E♭)": [39, 44, 49, 54, 58, 63],
    "Ganzton tiefer (D)": [38, 43, 48, 53, 57, 62],
    "Drop C (C G C F A D)": [36, 43, 48, 53, 57, 62],
    "DADGAD": [38, 45, 50, 55, 57, 62],
    "Open G (D G D G B D)": [38, 43, 50, 55, 59, 62],
    "Open D (D A D F♯ A D)": [38, 45, 50, 54, 57, 62],
    "Open E (E B E G♯ B E)": [40, 47, 52, 56, 59, 64],
    "7-saitig Standard (B E A D G B E)": [35, 40, 45, 50, 55, 59, 64],
    "7-saitig Drop A (A E A D G B E)": [33, 40, 45, 50, 55, 59, 64],
    "7-saitig Halbton tiefer (B♭)": [34, 39, 44, 49, 54, 58, 63],
    "8-saitig Standard (F♯ B E A D G B E)": [30, 35, 40, 45, 50, 55, 59, 64],
    "8-saitig Drop E (E B E A D G B E)": [28, 35, 40, 45, 50, 55, 59, 64],
    "8-saitig Halbton tiefer (F)": [29, 34, 39, 44, 49, 54, 58, 63],
    "8-saitig Ganzton tiefer (E)": [28, 33, 38, 43, 48, 53, 57, 62],
    "8-saitig Drop D♯ (D♯ A♯ D♯ G♯ C♯ F♯ A♯ D♯)": [27, 34, 39, 44, 49, 54, 58, 63],
}

MIDI_MIN, MIDI_MAX = 27, 88  # D♯1 .. E6 (inkl. 8-saitige Gitarre)


def note_name(midi, naming="international", spelling="sharp"):
    return NAMES[(naming, spelling)][midi % 12]


def note_octave(midi):
    return midi // 12 - 1


def full_name(midi, naming="international", spelling="sharp"):
    return f"{note_name(midi, naming, spelling)}{note_octave(midi)}"


def freq_to_midi(freq, a4=440.0):
    return 69.0 + 12.0 * math.log2(freq / a4)


def midi_to_freq(midi, a4=440.0):
    return a4 * 2.0 ** ((midi - 69) / 12.0)


# ----------------------------------------------------------------------------------------------
# Tonhöhenerkennung (YIN, FFT-beschleunigt)
# ----------------------------------------------------------------------------------------------
FREQ_MIN, FREQ_MAX = 36.0, 1400.0  # D1 .. ca. F6


def detect_pitch(x, sr, fmin=FREQ_MIN, fmax=FREQ_MAX, threshold=0.15):
    """Liefert (Frequenz, Konfidenz) oder (None, 0)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    w = n // 2
    tau_min = max(2, int(sr / fmax))
    tau_max = min(w - 1, int(sr / fmin) + 1)
    if tau_max <= tau_min + 2:
        return None, 0.0

    size = 1 << int(math.ceil(math.log2(n + w)))
    fx = np.fft.rfft(x, size)
    fw = np.fft.rfft(x[:w], size)
    corr = np.fft.irfft(fx * np.conj(fw), size)[: tau_max + 1]

    cs = np.concatenate(([0.0], np.cumsum(x * x)))
    taus = np.arange(tau_max + 1)
    d = cs[w] + (cs[taus + w] - cs[taus]) - 2.0 * corr
    d[0] = 0.0
    d = np.maximum(d, 0.0)

    cmnd = np.ones_like(d)
    running = np.cumsum(d[1:])
    running[running == 0] = 1e-12
    cmnd[1:] = d[1:] * taus[1:] / running

    cand = np.nonzero(cmnd[tau_min:tau_max] < threshold)[0]
    if len(cand) == 0:
        return None, 0.0
    tau = int(cand[0]) + tau_min
    while tau + 1 < tau_max and cmnd[tau + 1] < cmnd[tau]:
        tau += 1

    shift = 0.0
    if 1 <= tau < tau_max:
        a, b, c = cmnd[tau - 1], cmnd[tau], cmnd[tau + 1]
        denom = a - 2.0 * b + c
        if abs(denom) > 1e-12:
            shift = 0.5 * (a - c) / denom
            shift = max(-1.0, min(1.0, shift))
    return sr / (tau + shift), float(1.0 - cmnd[tau])


# ----------------------------------------------------------------------------------------------
# Audio
# ----------------------------------------------------------------------------------------------
API_ORDER = ["Windows WASAPI", "MME", "Windows DirectSound", "ASIO", "Windows WDM-KS"]


def list_input_devices():
    """{API-Name: [(index, name, max_channels, samplerate), ...]} in bevorzugter Reihenfolge."""
    apis = sd.query_hostapis()
    result = {}
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            api = apis[d["hostapi"]]["name"]
            result.setdefault(api, []).append((i, d["name"], d["max_input_channels"], d["default_samplerate"]))
    ordered = {}
    for api in API_ORDER:
        if api in result:
            ordered[api] = result.pop(api)
    ordered.update(result)
    return ordered


def default_input_device():
    apis = sd.query_hostapis()
    for wanted in API_ORDER:
        for api in apis:
            if api["name"] == wanted and api["default_input_device"] >= 0:
                return api["default_input_device"]
    try:
        dev = sd.default.device[0]
        return dev if dev is not None and dev >= 0 else None
    except Exception:
        return None


class AudioEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.stream = None
        self.sr = 44100
        self.channel = 0
        self.win = 4096
        self.buf = np.zeros(self.win * 2, dtype=np.float32)
        self.device_index = None
        self.overflow = False
        self.listener = None  # bekommt (Samples, ADC-Zeit) jedes Blocks – für die Fingerübungen
        self.in_latency = 0.01

    @property
    def running(self):
        return self.stream is not None and self.stream.active

    def stop(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        self.stream = None

    def start(self, device_index, channel):
        self.stop()
        info = sd.query_devices(device_index)
        sr = int(info["default_samplerate"]) or 44100
        max_ch = int(info["max_input_channels"])
        channel = max(0, min(channel, max_ch - 1))
        self.channel = channel
        self.sr = sr
        # Analysefenster ~85 ms, als Zweierpotenz
        self.win = 1 << int(math.ceil(math.log2(sr * 0.085)))
        with self.lock:
            self.buf = np.zeros(self.win * 2, dtype=np.float32)

        last_err = None
        for nch in sorted({channel + 1, max_ch}):
            for sr_try in (sr, 48000, 44100):
                try:
                    stream = sd.InputStream(device=device_index, channels=nch, samplerate=sr_try,
                                            dtype="float32", callback=self._callback, latency="low")
                    stream.start()
                    self.stream = stream
                    self.sr = sr_try
                    try:
                        self.in_latency = float(stream.latency)
                    except Exception:
                        self.in_latency = 0.01
                    self.win = 1 << int(math.ceil(math.log2(sr_try * 0.085)))
                    with self.lock:
                        self.buf = np.zeros(self.win * 2, dtype=np.float32)
                    self.device_index = device_index
                    return
                except Exception as e:  # noqa: BLE001
                    last_err = e
        raise last_err if last_err else RuntimeError("Unbekannter Fehler beim Öffnen des Geräts")

    def _callback(self, indata, frames, time_info, status):
        if status:
            self.overflow = True
        ch = min(self.channel, indata.shape[1] - 1)
        x = indata[:, ch]
        n = len(x)
        with self.lock:
            b = self.buf
            if n >= len(b):
                b[:] = x[-len(b):]
            else:
                b[:-n] = b[n:]
                b[-n:] = x
        lis = self.listener
        if lis is not None:
            adc = time_info.inputBufferAdcTime or (time_info.currentTime - self.in_latency)
            lis(x.copy(), adc)

    def latest(self):
        with self.lock:
            return self.buf[-self.win:].copy()


# ----------------------------------------------------------------------------------------------
# Sprache: Texte sind auf Deutsch geschrieben und dienen als Schlüssel für die Übersetzungen
# ----------------------------------------------------------------------------------------------
LANGUAGES = {"de": "Deutsch", "en": "English", "pt": "Português", "fr": "Français", "ar": "العربية"}
LANG = "de"
RTL_LANGS = ("ar",)

_TEXTS = [
    # (Deutsch, Englisch, Portugiesisch)
    ("Gitarren Notentrainer", "Guitar Note Trainer", "Treinador de Notas para Guitarra"),
    # Reiter
    ("Notentrainer", "Note Trainer", "Treinador de Notas"),
    ("Fingerübungen", "Finger Exercises", "Exercícios de Dedos"),
    ("Stimmgerät", "Tuner", "Afinador"),
    ("Statistik", "Statistics", "Estatísticas"),
    ("Optionen", "Options", "Opções"),
    # Notentrainer
    ("Erkannt:", "Detected:", "Detectado:"),
    ("Überspringen  (Leertaste)", "Skip  (Space)", "Pular  (Espaço)"),
    ("Start  (P)", "Start  (P)", "Iniciar  (P)"),
    ("Pause  (P)", "Pause  (P)", "Pausar  (P)"),
    ("Weiter  (P)", "Resume  (P)", "Continuar  (P)"),
    ("Sitzung zurücksetzen", "Reset session", "Reiniciar sessão"),
    ("Richtig: {correct}    Übersprungen: {skipped}    Serie: {streak} (beste {best})    Ø Zeit: {avg}",
     "Correct: {correct}    Skipped: {skipped}    Streak: {streak} (best {best})    Avg. time: {avg}",
     "Acertos: {correct}    Puladas: {skipped}    Sequência: {streak} (melhor {best})    Tempo médio: {avg}"),
    ("exakte Oktave", "exact octave", "oitava exata"),
    ("beliebige Oktave", "any octave", "qualquer oitava"),
    ("Bereich {lo} – {hi}  ·  {mode}", "Range {lo} – {hi}  ·  {mode}", "Extensão {lo} – {hi}  ·  {mode}"),
    ("Pausiert – klicken oder P zum Fortsetzen", "Paused – click or press P to resume",
     "Pausado – clique ou pressione P para continuar"),
    ("Klicken oder P zum Starten", "Click or press P to start", "Clique ou pressione P para começar"),
    ("Saite {n}: leer", "String {n}: open", "Corda {n}: solta"),
    ("Saite {n}: Bund {f}", "String {n}: fret {f}", "Corda {n}: casa {f}"),
    ("Außerhalb des Griffbretts", "Outside the fretboard", "Fora do braço"),
    # Stimmgerät
    ("Stimmung:", "Tuning:", "Afinação:"),
    ("↑ höher", "↑ higher", "↑ mais agudo"),
    ("↓ tiefer", "↓ lower", "↓ mais grave"),
    ("Kammerton A4 = {a4} Hz", "Reference pitch A4 = {a4} Hz", "Diapasão A4 = {a4} Hz"),
    ("{freq} Hz    {cents} Cent", "{freq} Hz    {cents} cents", "{freq} Hz    {cents} cents"),
    ("Spiele eine Saite an", "Play a string", "Toque uma corda"),
    # Statistik
    ("Verlauf löschen", "Clear history", "Apagar histórico"),
    ("Den gesamten Lernverlauf löschen?\nAlle Noten gelten danach wieder als ungeübt.",
     "Delete the entire learning history?\nAll notes will be treated as unpracticed again.",
     "Apagar todo o histórico de aprendizado?\nTodas as notas voltarão a ser consideradas não praticadas."),
    ("aus", "off", "desligado"),
    ("normal", "normal", "normal"),
    ("stark", "strong", "forte"),
    ("{total} Versuche im aktuellen Tonumfang  ·  Schwere Noten bevorzugen: {focus} (änderbar unter Optionen)",
     "{total} attempts in the current range  ·  Prefer difficult notes: {focus} (change under Options)",
     "{total} tentativas na extensão atual  ·  Priorizar notas difíceis: {focus} (alterável em Opções)"),
    ("Schwierigkeit je Note", "Difficulty per note", "Dificuldade por nota"),
    ("leicht", "easy", "fácil"),
    ("mittel", "medium", "média"),
    ("schwer", "hard", "difícil"),
    ("noch nicht geübt", "not practiced yet", "ainda não praticada"),
    ("Deine schwierigsten Noten", "Your most difficult notes", "Suas notas mais difíceis"),
    ("Note", "Note", "Nota"),
    ("Versuche", "Attempts", "Tentativas"),
    ("Richtig", "Correct", "Acertos"),
    ("Übersprungen", "Skipped", "Puladas"),
    ("Fehlgriffe", "Wrong notes", "Erros"),
    ("Ø Zeit", "Avg. time", "Tempo médio"),
    ("Schwierigkeit", "Difficulty", "Dificuldade"),
    ("Chance", "Chance", "Chance"),
    ("Noch keine Daten. Übe im Notentrainer, dann siehst du hier, welche Noten dir schwerfallen.",
     "No data yet. Practice in the Note Trainer, then you'll see here which notes are difficult for you.",
     "Ainda não há dados. Pratique no Treinador de Notas e verá aqui quais notas são difíceis para você."),
    # Fingerübungen
    ("Chromatisch 1-2-3-4 (hoch & runter)", "Chromatic 1-2-3-4 (up & down)",
     "Cromático 1-2-3-4 (subindo e descendo)"),
    ("Spinne 1-3-2-4 (hoch & runter)", "Spider 1-3-2-4 (up & down)", "Aranha 1-3-2-4 (subindo e descendo)"),
    ("Spinne 1-2-4-3 (hoch & runter)", "Spider 1-2-4-3 (up & down)", "Aranha 1-2-4-3 (subindo e descendo)"),
    ("Chromatisch mit Lagenwechsel (+1 Bund pro Durchgang)", "Chromatic with position shift (+1 fret per round)",
     "Cromático com mudança de posição (+1 casa por rodada)"),
    ("Viertel (1 pro Schlag)", "Quarter notes (1 per beat)", "Semínimas (1 por tempo)"),
    ("Achtel (2 pro Schlag)", "Eighth notes (2 per beat)", "Colcheias (2 por tempo)"),
    ("Triolen (3 pro Schlag)", "Triplets (3 per beat)", "Tercinas (3 por tempo)"),
    ("Sechzehntel (4 pro Schlag)", "Sixteenth notes (4 per beat)", "Semicolcheias (4 por tempo)"),
    ("Perfekt", "Perfect", "Perfeito"),
    ("Gut", "Good", "Bom"),
    ("OK", "OK", "OK"),
    ("zu früh", "too early", "adiantado"),
    ("zu spät", "too late", "atrasado"),
    ("Verpasst", "Missed", "Perdida"),
    ("falscher Ton", "wrong note", "nota errada"),
    ("Übung:", "Exercise:", "Exercício:"),
    ("Tempo:", "Tempo:", "Andamento:"),
    ("Notenwert:", "Note value:", "Figura:"),
    ("Startbund:", "Start fret:", "Casa inicial:"),
    ("Durchgänge:", "Rounds:", "Repetições:"),
    ("▶  Start  (Leertaste)", "▶  Start  (Space)", "▶  Iniciar  (Espaço)"),
    ("■  Stopp  (Leertaste)", "■  Stop  (Space)", "■  Parar  (Espaço)"),
    ("Latenz kalibrieren", "Calibrate latency", "Calibrar latência"),
    ("Latenz-Ausgleich:", "Latency compensation:", "Compensação de latência:"),
    ("Klick", "Click", "Clique"),
    ("Bestwert: {score} Punkte · {grade}", "Best: {score} points · {grade}", "Recorde: {score} pontos · {grade}"),
    ("Noch kein Bestwert bei diesen Einstellungen", "No best score with these settings yet",
     "Ainda sem recorde com estas configurações"),
    ("Kein Audio-Eingang aktiv – bitte unter Optionen ein Gerät wählen.",
     "No audio input active – please select a device under Options.",
     "Nenhuma entrada de áudio ativa – selecione um dispositivo em Opções."),
    ("Klick-Ausgabe konnte nicht geöffnet werden ({err}) – ohne Klick.",
     "Could not open the click output ({err}) – continuing without click.",
     "Não foi possível abrir a saída do clique ({err}) – sem clique."),
    ("Abgebrochen.", "Cancelled.", "Cancelado."),
    ("Neuer Rekord!  (vorher {score} Punkte)", "New record!  (previously {score} points)",
     "Novo recorde!  (antes {score} pontos)"),
    ("Bestwert: {score} Punkte ({grade})", "Best: {score} points ({grade})", "Recorde: {score} pontos ({grade})"),
    ("Kalibrierung fehlgeschlagen: nur {n} von 8 Anschlägen erkannt. "
     "Lauter spielen oder die Empfindlichkeit unter Optionen anpassen.",
     "Calibration failed: only {n} of 8 strokes detected. Play louder or adjust the sensitivity under Options.",
     "A calibração falhou: apenas {n} de 8 ataques detectados. "
     "Toque mais forte ou ajuste a sensibilidade em Opções."),
    ("Latenz-Ausgleich auf {ms} ms gesetzt ({n} von 8 Anschlägen erkannt).",
     "Latency compensation set to {ms} ms ({n} of 8 strokes detected).",
     "Compensação de latência definida em {ms} ms ({n} de 8 ataques detectados)."),
    ("  Die Anschläge waren recht unregelmäßig – am besten nochmal kalibrieren.",
     "  The strokes were rather uneven – better calibrate again.",
     "  Os ataques foram bem irregulares – é melhor calibrar novamente."),
    ("Audio-Eingang wurde beendet.", "The audio input was stopped.", "A entrada de áudio foi encerrada."),
    ("erkannt", "detected", "detectado"),
    ("nicht erkannt", "not detected", "não detectado"),
    ("Bereit …", "Ready …", "Pronto …"),
    ("Latenz-Kalibrierung: nach den 4 Vorzählern 8× im Takt anschlagen",
     "Latency calibration: after the 4 count-in beats, strike 8× in time",
     "Calibração de latência: após os 4 tempos de contagem, toque 8× no tempo"),
    ("PUNKTE", "POINTS", "PONTOS"),
    ("MULTIPLIKATOR", "MULTIPLIER", "MULTIPLICADOR"),
    ("SERIE", "STREAK", "SEQUÊNCIA"),
    ("NOTEN", "NOTES", "NOTAS"),
    ("RHYTHMUS", "RHYTHM", "RITMO"),
    ("{n} Noten · {bpm} BPM · ca. {sec} s", "{n} notes · {bpm} BPM · approx. {sec} s",
     "{n} notas · {bpm} BPM · aprox. {sec} s"),
    ("Start mit der Leertaste oder „▶ Start“ – nach 4 Vorzählern geht es los.",
     "Press Space or “▶ Start” – it begins after 4 count-in beats.",
     "Pressione Espaço ou “▶ Iniciar” – começa após 4 tempos de contagem."),
    ("Tipp: Einmal „Latenz kalibrieren“ für ein genaues Rhythmus-Scoring.",
     "Tip: Run “Calibrate latency” once for accurate rhythm scoring.",
     "Dica: execute “Calibrar latência” uma vez para uma avaliação de ritmo precisa."),
    ("Ergebnis", "Result", "Resultado"),
    ("{score} Punkte", "{score} points", "{score} pontos"),
    ("Noten getroffen", "Notes hit", "Notas certas"),
    ("Rhythmus", "Rhythm", "Ritmo"),
    ("genau im Takt", "right on the beat", "exatamente no tempo"),
    ("im Schnitt {ms} ms zu früh", "on average {ms} ms early", "em média {ms} ms adiantado"),
    ("im Schnitt {ms} ms zu spät", "on average {ms} ms late", "em média {ms} ms atrasado"),
    ("Timing: {tend}   ·   beste Serie: {best}", "Timing: {tend}   ·   best streak: {best}",
     "Timing: {tend}   ·   melhor sequência: {best}"),
    ("Leertaste = nochmal", "Space = again", "Espaço = de novo"),
    # Guitar-Pro-Import
    ("GP5 importieren …", "Import GP5 …", "Importar GP5 …"),
    ("Aus Datei: {tuning}", "From file: {tuning}", "Do arquivo: {tuning}"),
    ("Guitar-Pro-Datei öffnen", "Open Guitar Pro file", "Abrir arquivo do Guitar Pro"),
    ("Guitar Pro 3–5", "Guitar Pro 3–5", "Guitar Pro 3–5"),
    ("Alle Dateien", "All files", "Todos os arquivos"),
    ("Nur Guitar-Pro-3/4/5-Dateien werden unterstützt. In Guitar Pro über "
     "„Datei › Exportieren › Guitar Pro 5“ speichern.",
     "Only Guitar Pro 3/4/5 files are supported. In Guitar Pro, save via “File › Export › Guitar Pro 5”.",
     "Apenas arquivos do Guitar Pro 3/4/5 são suportados. No Guitar Pro, salve via "
     "“Arquivo › Exportar › Guitar Pro 5”."),
    ("Datei konnte nicht gelesen werden: {err}", "Could not read the file: {err}",
     "Não foi possível ler o arquivo: {err}"),
    ("Keine Gitarrenspur mit Noten gefunden.", "No guitar track with notes found.",
     "Nenhuma faixa de guitarra com notas encontrada."),
    ("„{name}“ importiert: {n} Noten, {bars} Takte, {strings} Saiten ({tuning}), Tempo {bpm} BPM.",
     "“{name}” imported: {n} notes, {bars} bars, {strings} strings ({tuning}), tempo {bpm} BPM.",
     "“{name}” importado: {n} notas, {bars} compassos, {strings} cordas ({tuning}), andamento {bpm} BPM."),
    ("Spur wählen", "Choose track", "Escolher faixa"),
    ("Die Datei enthält mehrere Spuren. Welche möchtest du üben?",
     "The file contains several tracks. Which one do you want to practice?",
     "O arquivo contém várias faixas. Qual você quer praticar?"),
    ("Saiten", "strings", "cordas"),
    ("Abbrechen", "Cancel", "Cancelar"),
    ("Muster entfernen", "Remove pattern", "Remover padrão"),
    ("„{name}“ aus der Übungsliste entfernen?", "Remove “{name}” from the exercise list?",
     "Remover “{name}” da lista de exercícios?"),
    ("Muster aus {file} · Stimmung: {tuning}", "Pattern from {file} · Tuning: {tuning}",
     "Padrão de {file} · Afinação: {tuning}"),
    # Band-Modus (Karaoke)
    ("♫ Band: an  (B)", "♫ Band: on  (B)", "♫ Banda: ligada  (B)"),
    ("♫ Band: aus  (B)", "♫ Band: off  (B)", "♫ Banda: desligada  (B)"),
    ("Begleitung wird vorbereitet …", "Preparing the backing band …", "Preparando o acompanhamento …"),
    ("Begleitung konnte nicht erzeugt werden: {err}", "Could not create the backing band: {err}",
     "Não foi possível gerar o acompanhamento: {err}"),
    ("♫ Band spielt mit: {tracks}", "♫ Band plays along: {tracks}", "♫ A banda acompanha: {tracks}"),
    ("♫ Band verfügbar ({tracks}) – mit „♫ Band“ oder B einschalten.",
     "♫ Band available ({tracks}) – switch on with “♫ Band” or B.",
     "♫ Banda disponível ({tracks}) – ative com “♫ Banda” ou B."),
    ("Für den Band-Modus „{file}“ bitte erneut importieren.", "Re-import “{file}” to use the band mode.",
     "Importe “{file}” novamente para usar o modo banda."),
    # Statistik Fingerübungen
    ("Alle aufgezeichneten Fingerübungen und Bestwerte löschen?",
     "Delete all recorded finger exercises and best scores?",
     "Apagar todos os exercícios registrados e recordes?"),
    ("Alle Übungen", "All exercises", "Todos os exercícios"),
    ("{n} Durchgänge · {min} min geübt · Ø Noten {np} % · Ø Rhythmus {rp} %",
     "{n} runs · {min} min practiced · avg. notes {np} % · avg. rhythm {rp} %",
     "{n} execuções · {min} min praticados · notas Ø {np} % · ritmo Ø {rp} %"),
    ("Jeder abgeschlossene Durchgang in den Fingerübungen wird hier aufgezeichnet.",
     "Every completed finger exercise run is recorded here.",
     "Cada execução concluída dos exercícios é registrada aqui."),
    ("Fortschritt", "Progress", "Progresso"),
    ("Noten", "Notes", "Notas"),
    ("Noch keine Durchgänge aufgezeichnet.", "No runs recorded yet.", "Nenhuma execução registrada ainda."),
    ("Sauber gespielt je Saite", "Played cleanly per string", "Tocado limpo por corda"),
    ("Saite {n}", "String {n}", "Corda {n}"),
    ("richtiger Ton und Timing mindestens „OK“", "correct note and timing at least “OK”",
     "nota certa e timing pelo menos “OK”"),
    ("Deine Übungen", "Your exercises", "Seus exercícios"),
    ("Ø = letzte 5 Durchgänge · Bestes Tempo = mit Note B oder besser · Zeile anklicken = filtern", "avg. = last 5 runs · best tempo = with grade B or better · click a row to filter",
     "Ø = últimas 5 execuções · melhor BPM = com nota B ou melhor · clique numa linha para filtrar"),
    ("Übung", "Exercise", "Exercício"),
    ("Durchgänge", "Runs", "Execuções"),
    ("Zuletzt", "Last", "Última"),
    ("Bestes Tempo", "Best tempo", "Melhor BPM"),
    ("Bestwert", "Best score", "Recorde"),
    ("Ø Noten", "Avg. notes", "Notas Ø"),
    ("Ø Rhythmus", "Avg. rhythm", "Ritmo Ø"),
    ("Timing", "Timing", "Timing"),
    ("Noch keine Daten. Spiele eine Übung bis zum Ende, dann erscheint sie hier.",
     "No data yet. Play an exercise to the end and it will appear here.",
     "Ainda não há dados. Toque um exercício até o fim e ele aparecerá aqui."),
    # Optionen
    ("Audio-Eingang", "Audio input", "Entrada de áudio"),
    ("Treiber / API:", "Driver / API:", "Driver / API:"),
    ("Geräteliste aktualisieren", "Refresh device list", "Atualizar lista de dispositivos"),
    ("Eingangsgerät:", "Input device:", "Dispositivo de entrada:"),
    ("Kanal:", "Channel:", "Canal:"),
    ("Kanal {n}", "Channel {n}", "Canal {n}"),
    ("Pegel:", "Level:", "Nível:"),
    ("Empfindlichkeit\n(Rauschschwelle):", "Sensitivity\n(noise gate):", "Sensibilidade\n(limiar de ruído):"),
    ("Klick-Ausgabe\n(Fingerübungen):", "Click output\n(finger exercises):", "Saída do clique\n(exercícios):"),
    ("Standard", "Default", "Padrão"),
    ("Tiefster Ton:", "Lowest note:", "Nota mais grave:"),
    ("Höchster Ton:", "Highest note:", "Nota mais aguda:"),
    ("Vorzeichen:", "Accidentals:", "Acidentes:"),
    ("Nur Stammtöne", "Natural notes only", "Só notas naturais"),
    ("♯ und ♭", "♯ and ♭", "♯ e ♭"),
    ("Anzeige:", "Display:", "Exibição:"),
    ("Notenname", "Note name", "Nome da nota"),
    ("Notenschrift", "Notation", "Partitura"),
    ("Beides", "Both", "Ambos"),
    ("Exakte Oktave muss getroffen werden", "Exact octave required", "Exigir a oitava exata"),
    ("Oktavzahl beim Notennamen anzeigen", "Show octave number with the note name",
     "Mostrar número da oitava no nome da nota"),
    ("Griffpositionen als Hilfe anzeigen", "Show fret positions as a hint", "Mostrar posições no braço como ajuda"),
    ("Schwere Noten\nbevorzugen:", "Prefer difficult\nnotes:", "Priorizar notas\ndifíceis:"),
    ("Aus (reiner Zufall)", "Off (pure random)", "Desligado (puro acaso)"),
    ("Normal", "Normal", "Normal"),
    ("Stark", "Strong", "Forte"),
    ("Allgemein", "General", "Geral"),
    ("Sprache:", "Language:", "Idioma:"),
    ("Notennamen:", "Note names:", "Nomes das notas:"),
    ("International (… A B C)", "International (… A B C)", "Internacional (… A B C)"),
    ("Deutsch (… A H C, Fis, Es)", "German (… A H C, Fis, Es)", "Alemão (… A H C, Fis, Es)"),
    ("Kammerton A4:", "Reference A4:", "Diapasão A4:"),
    ("Erkennung", "Detection", "Detecção"),
    ("Toleranz:", "Tolerance:", "Tolerância:"),
    ("Haltezeit:", "Hold time:", "Sustentação:"),
    ("Toleranz = wie genau die Note gestimmt sein muss.\n"
     "Haltezeit = wie lange der Ton stabil klingen muss.\n"
     "Einstellungen werden automatisch gespeichert.",
     "Tolerance = how precisely the note must be in tune.\n"
     "Hold time = how long the note must ring steadily.\n"
     "Settings are saved automatically.",
     "Tolerância = quão afinada a nota precisa estar.\n"
     "Sustentação = quanto tempo a nota precisa soar estável.\n"
     "As configurações são salvas automaticamente."),
    ("Kein Audio-Eingang gefunden. Bitte Mikrofon / Interface anschließen und "
     "„Geräteliste aktualisieren“ klicken.",
     "No audio input found. Please connect a microphone / interface and click “Refresh device list”.",
     "Nenhuma entrada de áudio encontrada. Conecte um microfone / interface e clique em "
     "“Atualizar lista de dispositivos”."),
    ("   (leere {n}. Saite)", "   (open string {n})", "   (corda {n} solta)"),
    ("   (12. Bund, hohe E-Saite)", "   (12th fret, high E string)", "   (casa 12, corda Mi aguda)"),
    ("   (24. Bund, hohe E-Saite)", "   (24th fret, high E string)", "   (casa 24, corda Mi aguda)"),
    ("{db} dB  (gelbe Linie im Pegel)", "{db} dB  (yellow line in the meter)", "{db} dB  (linha amarela no medidor)"),
    ("± {n} Cent", "± {n} cents", "± {n} cents"),
    ("✓ Aktiv: {name}  ·  {api}  ·  Kanal {ch}  ·  {sr} Hz", "✓ Active: {name}  ·  {api}  ·  Channel {ch}  ·  {sr} Hz",
     "✓ Ativo: {name}  ·  {api}  ·  Canal {ch}  ·  {sr} Hz"),
    ("✗ Gerät konnte nicht geöffnet werden: {err}\nTipp: anderen Treiber (z. B. MME) oder anderes Gerät wählen. "
     "Unter Windows-Einstellungen › Datenschutz › Mikrofon den Zugriff für Desktop-Apps erlauben.",
     "✗ Could not open the device: {err}\nTip: choose a different driver (e.g. MME) or device. "
     "Under Windows Settings › Privacy › Microphone, allow access for desktop apps.",
     "✗ Não foi possível abrir o dispositivo: {err}\nDica: escolha outro driver (ex.: MME) ou outro dispositivo. "
     "Em Configurações do Windows › Privacidade › Microfone, permita o acesso para aplicativos da área de trabalho."),
]
# Französisch und Arabisch: deutscher Text → (Französisch, Arabisch)
_TEXTS_FR_AR = {
    "Gitarren Notentrainer": ("Entraîneur de notes pour guitare", "مدرّب النوتات للغيتار"),
    "Notentrainer": ("Entraîneur de notes", "مدرّب النوتات"),
    "Fingerübungen": ("Exercices de doigts", "تمارين الأصابع"),
    "Stimmgerät": ("Accordeur", "الموالِف"),
    "Statistik": ("Statistiques", "الإحصائيات"),
    "Optionen": ("Options", "الخيارات"),
    "Erkannt:": ("Détecté :", "المُكتشَف:"),
    "Überspringen  (Leertaste)": ("Passer  (Espace)", "تخطٍّ  (مسافة)"),
    "Start  (P)": ("Démarrer  (P)", "ابدأ  (P)"),
    "Pause  (P)": ("Pause  (P)", "إيقاف مؤقت  (P)"),
    "Weiter  (P)": ("Reprendre  (P)", "متابعة  (P)"),
    "Sitzung zurücksetzen": ("Réinitialiser la session", "إعادة ضبط الجلسة"),
    "Richtig: {correct}    Übersprungen: {skipped}    Serie: {streak} (beste {best})    Ø Zeit: {avg}":
        ("Justes : {correct}    Passées : {skipped}    Série : {streak} (meilleure {best})    Temps moyen : {avg}",
         "صحيحة: {correct}    متخطّاة: {skipped}    السلسلة: {streak} (الأفضل {best})    متوسط الوقت: {avg}"),
    "exakte Oktave": ("octave exacte", "الأوكتاف الدقيق"),
    "beliebige Oktave": ("n'importe quelle octave", "أي أوكتاف"),
    "Bereich {lo} – {hi}  ·  {mode}": ("Plage {lo} – {hi}  ·  {mode}", "النطاق {lo} – {hi}  ·  {mode}"),
    "Pausiert – klicken oder P zum Fortsetzen": ("En pause – cliquez ou appuyez sur P pour reprendre",
                                                 "متوقف مؤقتًا – انقر أو اضغط P للمتابعة"),
    "Klicken oder P zum Starten": ("Cliquez ou appuyez sur P pour commencer", "انقر أو اضغط P للبدء"),
    "Saite {n}: leer": ("Corde {n} : à vide", "الوتر {n}: مفتوح"),
    "Saite {n}: Bund {f}": ("Corde {n} : case {f}", "الوتر {n}: الدستان {f}"),
    "Außerhalb des Griffbretts": ("Hors du manche", "خارج زند الغيتار"),
    # Stimmgerät
    "Stimmung:": ("Accordage :", "الدوزان:"),
    "↑ höher": ("↑ plus aigu", "↑ أعلى"),
    "↓ tiefer": ("↓ plus grave", "↓ أخفض"),
    "Kammerton A4 = {a4} Hz": ("Diapason A4 = {a4} Hz", "النغمة المرجعية A4 = {a4} Hz"),
    "{freq} Hz    {cents} Cent": ("{freq} Hz    {cents} cents", "{freq} Hz    {cents} سنت"),
    "Spiele eine Saite an": ("Jouez une corde", "اعزف على وتر"),
    # Statistik
    "Verlauf löschen": ("Effacer l'historique", "حذف السجل"),
    "Den gesamten Lernverlauf löschen?\nAlle Noten gelten danach wieder als ungeübt.":
        ("Effacer tout l'historique d'apprentissage ?\nToutes les notes seront de nouveau considérées comme non travaillées.",
         "حذف سجل التعلّم بالكامل؟\nستُعتبر جميع النوتات بعد ذلك غير مُتدرَّب عليها."),
    "aus": ("désactivé", "إيقاف"),
    "normal": ("normal", "عادي"),
    "stark": ("fort", "قوي"),
    "{total} Versuche im aktuellen Tonumfang  ·  Schwere Noten bevorzugen: {focus} (änderbar unter Optionen)":
        ("{total} essais dans la plage actuelle  ·  Privilégier les notes difficiles : {focus} (modifiable dans Options)",
         "{total} محاولة في النطاق الحالي  ·  تفضيل النوتات الصعبة: {focus} (يمكن تغييره في الخيارات)"),
    "Schwierigkeit je Note": ("Difficulté par note", "الصعوبة لكل نوتة"),
    "leicht": ("facile", "سهلة"),
    "mittel": ("moyenne", "متوسطة"),
    "schwer": ("difficile", "صعبة"),
    "noch nicht geübt": ("pas encore travaillée", "لم يُتدرَّب عليها بعد"),
    "Deine schwierigsten Noten": ("Vos notes les plus difficiles", "أصعب النوتات لديك"),
    "Note": ("Note", "النوتة"),
    "Versuche": ("Essais", "المحاولات"),
    "Richtig": ("Justes", "صحيحة"),
    "Übersprungen": ("Passées", "متخطّاة"),
    "Fehlgriffe": ("Erreurs", "أخطاء"),
    "Ø Zeit": ("Temps moy.", "متوسط الوقت"),
    "Schwierigkeit": ("Difficulté", "الصعوبة"),
    "Chance": ("Probabilité", "الاحتمال"),
    "Noch keine Daten. Übe im Notentrainer, dann siehst du hier, welche Noten dir schwerfallen.":
        ("Pas encore de données. Entraînez-vous dans l'Entraîneur de notes pour voir ici les notes qui vous posent problème.",
         "لا توجد بيانات بعد. تدرّب في مدرّب النوتات، وسترى هنا النوتات التي تجدها صعبة."),
    # Fingerübungen
    "Chromatisch 1-2-3-4 (hoch & runter)": ("Chromatique 1-2-3-4 (montée et descente)", "كروماتيكي 1-2-3-4 (صعودًا ونزولًا)"),
    "Spinne 1-3-2-4 (hoch & runter)": ("Araignée 1-3-2-4 (montée et descente)", "العنكبوت 1-3-2-4 (صعودًا ونزولًا)"),
    "Spinne 1-2-4-3 (hoch & runter)": ("Araignée 1-2-4-3 (montée et descente)", "العنكبوت 1-2-4-3 (صعودًا ونزولًا)"),
    "Chromatisch mit Lagenwechsel (+1 Bund pro Durchgang)":
        ("Chromatique avec changement de position (+1 case par tour)", "كروماتيكي مع تغيير الوضعية (+1 دستان لكل جولة)"),
    "Viertel (1 pro Schlag)": ("Noires (1 par temps)", "سوداء (1 لكل نبضة)"),
    "Achtel (2 pro Schlag)": ("Croches (2 par temps)", "ذات السن (2 لكل نبضة)"),
    "Triolen (3 pro Schlag)": ("Triolets (3 par temps)", "ثلاثيات (3 لكل نبضة)"),
    "Sechzehntel (4 pro Schlag)": ("Doubles croches (4 par temps)", "ذات السنّين (4 لكل نبضة)"),
    "Perfekt": ("Parfait", "ممتاز"),
    "Gut": ("Bien", "جيد"),
    "OK": ("OK", "مقبول"),
    "zu früh": ("trop tôt", "مبكر جدًا"),
    "zu spät": ("trop tard", "متأخر جدًا"),
    "Verpasst": ("Manquée", "فائتة"),
    "falscher Ton": ("mauvaise note", "نوتة خاطئة"),
    "Übung:": ("Exercice :", "التمرين:"),
    "Tempo:": ("Tempo :", "السرعة:"),
    "Notenwert:": ("Valeur de note :", "قيمة النوتة:"),
    "Startbund:": ("Case de départ :", "دستان البداية:"),
    "Durchgänge:": ("Tours :", "الجولات:"),
    "▶  Start  (Leertaste)": ("▶  Démarrer  (Espace)", "▶  ابدأ  (مسافة)"),
    "■  Stopp  (Leertaste)": ("■  Arrêter  (Espace)", "■  إيقاف  (مسافة)"),
    "Latenz kalibrieren": ("Calibrer la latence", "معايرة زمن التأخير"),
    "Latenz-Ausgleich:": ("Compensation de latence :", "تعويض التأخير:"),
    "Klick": ("Clic", "النقرة"),
    "Bestwert: {score} Punkte · {grade}": ("Record : {score} points · {grade}", "أفضل نتيجة: {score} نقطة · {grade}"),
    "Noch kein Bestwert bei diesen Einstellungen": ("Pas encore de record avec ces réglages",
                                                    "لا توجد أفضل نتيجة بهذه الإعدادات بعد"),
    "Kein Audio-Eingang aktiv – bitte unter Optionen ein Gerät wählen.":
        ("Aucune entrée audio active – veuillez choisir un périphérique dans Options.",
         "لا يوجد إدخال صوتي نشط – يرجى اختيار جهاز في الخيارات."),
    "Klick-Ausgabe konnte nicht geöffnet werden ({err}) – ohne Klick.":
        ("Impossible d'ouvrir la sortie du clic ({err}) – sans clic.", "تعذّر فتح مخرج النقرة ({err}) – المتابعة بدون نقرة."),
    "Abgebrochen.": ("Annulé.", "تم الإلغاء."),
    "Neuer Rekord!  (vorher {score} Punkte)": ("Nouveau record !  (avant : {score} points)",
                                               "رقم قياسي جديد!  (سابقًا {score} نقطة)"),
    "Bestwert: {score} Punkte ({grade})": ("Record : {score} points ({grade})", "أفضل نتيجة: {score} نقطة ({grade})"),
    "Kalibrierung fehlgeschlagen: nur {n} von 8 Anschlägen erkannt. "
    "Lauter spielen oder die Empfindlichkeit unter Optionen anpassen.":
        ("Échec de la calibration : seulement {n} attaques sur 8 détectées. "
         "Jouez plus fort ou ajustez la sensibilité dans Options.",
         "فشلت المعايرة: تم اكتشاف {n} من 8 ضربات فقط. اعزف بقوة أكبر أو اضبط الحساسية في الخيارات."),
    "Latenz-Ausgleich auf {ms} ms gesetzt ({n} von 8 Anschlägen erkannt).":
        ("Compensation de latence réglée sur {ms} ms ({n} attaques sur 8 détectées).",
         "تم ضبط تعويض التأخير على {ms} ms (تم اكتشاف {n} من 8 ضربات)."),
    "  Die Anschläge waren recht unregelmäßig – am besten nochmal kalibrieren.":
        ("  Les attaques étaient assez irrégulières – mieux vaut recalibrer.",
         "  كانت الضربات غير منتظمة إلى حد ما – يُفضّل إعادة المعايرة."),
    "Audio-Eingang wurde beendet.": ("L'entrée audio a été arrêtée.", "تم إيقاف الإدخال الصوتي."),
    "erkannt": ("détecté", "مُكتشَف"),
    "nicht erkannt": ("non détecté", "غير مُكتشَف"),
    "Bereit …": ("Prêt …", "استعد …"),
    "Latenz-Kalibrierung: nach den 4 Vorzählern 8× im Takt anschlagen":
        ("Calibration de la latence : après les 4 temps de décompte, jouez 8× en rythme",
         "معايرة التأخير: بعد 4 عدّات تمهيدية، اضرب 8 مرات مع الإيقاع"),
    "PUNKTE": ("POINTS", "النقاط"),
    "MULTIPLIKATOR": ("MULTIPLICATEUR", "المضاعِف"),
    "SERIE": ("SÉRIE", "السلسلة"),
    "NOTEN": ("NOTES", "النوتات"),
    "RHYTHMUS": ("RYTHME", "الإيقاع"),
    "{n} Noten · {bpm} BPM · ca. {sec} s": ("{n} notes · {bpm} BPM · env. {sec} s", "{n} نوتة · {bpm} BPM · حوالي {sec} ث"),
    "Start mit der Leertaste oder „▶ Start“ – nach 4 Vorzählern geht es los.":
        ("Appuyez sur Espace ou « ▶ Démarrer » – ça commence après 4 temps de décompte.",
         "اضغط مسافة أو «▶ ابدأ» – يبدأ التمرين بعد 4 عدّات تمهيدية."),
    "Tipp: Einmal „Latenz kalibrieren“ für ein genaues Rhythmus-Scoring.":
        ("Astuce : lancez une fois « Calibrer la latence » pour une évaluation précise du rythme.",
         "نصيحة: نفّذ «معايرة زمن التأخير» مرة واحدة لتقييم دقيق للإيقاع."),
    "Ergebnis": ("Résultat", "النتيجة"),
    "{score} Punkte": ("{score} points", "{score} نقطة"),
    "Noten getroffen": ("Notes justes", "النوتات الصحيحة"),
    "Rhythmus": ("Rythme", "الإيقاع"),
    "genau im Takt": ("pile dans le temps", "على الإيقاع تمامًا"),
    "im Schnitt {ms} ms zu früh": ("en moyenne {ms} ms trop tôt", "في المتوسط {ms} ms مبكرًا"),
    "im Schnitt {ms} ms zu spät": ("en moyenne {ms} ms trop tard", "في المتوسط {ms} ms متأخرًا"),
    "Timing: {tend}   ·   beste Serie: {best}": ("Timing : {tend}   ·   meilleure série : {best}",
                                                   "التوقيت: {tend}   ·   أفضل سلسلة: {best}"),
    "Leertaste = nochmal": ("Espace = recommencer", "مسافة = مرة أخرى"),
    # Guitar-Pro-Import
    "GP5 importieren …": ("Importer GP5 …", "استيراد GP5 …"),
    "Aus Datei: {tuning}": ("Depuis le fichier : {tuning}", "من الملف: {tuning}"),
    "Guitar-Pro-Datei öffnen": ("Ouvrir un fichier Guitar Pro", "فتح ملف Guitar Pro"),
    "Guitar Pro 3–5": ("Guitar Pro 3–5", "Guitar Pro 3–5"),
    "Alle Dateien": ("Tous les fichiers", "كل الملفات"),
    "Nur Guitar-Pro-3/4/5-Dateien werden unterstützt. In Guitar Pro über "
    "„Datei › Exportieren › Guitar Pro 5“ speichern.":
        ("Seuls les fichiers Guitar Pro 3/4/5 sont pris en charge. Dans Guitar Pro, enregistrez via "
         "« Fichier › Exporter › Guitar Pro 5 ».",
         "يتم دعم ملفات Guitar Pro 3/4/5 فقط. في Guitar Pro احفظ عبر «ملف › تصدير › Guitar Pro 5»."),
    "Datei konnte nicht gelesen werden: {err}": ("Impossible de lire le fichier : {err}", "تعذّرت قراءة الملف: {err}"),
    "Keine Gitarrenspur mit Noten gefunden.": ("Aucune piste de guitare avec des notes trouvée.",
                                               "لم يتم العثور على مسار غيتار يحتوي على نوتات."),
    "„{name}“ importiert: {n} Noten, {bars} Takte, {strings} Saiten ({tuning}), Tempo {bpm} BPM.":
        ("« {name} » importé : {n} notes, {bars} mesures, {strings} cordes ({tuning}), tempo {bpm} BPM.",
         "تم استيراد «{name}»: {n} نوتة، {bars} مازورة، {strings} أوتار ({tuning})، السرعة {bpm} BPM."),
    "Spur wählen": ("Choisir la piste", "اختيار المسار"),
    "Die Datei enthält mehrere Spuren. Welche möchtest du üben?":
        ("Le fichier contient plusieurs pistes. Laquelle voulez-vous travailler ?",
         "يحتوي الملف على عدة مسارات. أيّها تريد أن تتدرّب عليه؟"),
    "Saiten": ("cordes", "أوتار"),
    "Abbrechen": ("Annuler", "إلغاء"),
    "Muster entfernen": ("Supprimer le motif", "إزالة النمط"),
    "„{name}“ aus der Übungsliste entfernen?": ("Retirer « {name} » de la liste des exercices ?",
                                                "إزالة «{name}» من قائمة التمارين؟"),
    "Muster aus {file} · Stimmung: {tuning}": ("Motif de {file} · Accordage : {tuning}", "نمط من {file} · الدوزان: {tuning}"),
    # Band-Modus
    "♫ Band: an  (B)": ("♫ Groupe : activé  (B)", "♫ الفرقة: تشغيل  (B)"),
    "♫ Band: aus  (B)": ("♫ Groupe : désactivé  (B)", "♫ الفرقة: إيقاف  (B)"),
    "Begleitung wird vorbereitet …": ("Préparation de l'accompagnement …", "جارٍ تحضير المرافقة …"),
    "Begleitung konnte nicht erzeugt werden: {err}": ("Impossible de générer l'accompagnement : {err}",
                                                      "تعذّر إنشاء المرافقة: {err}"),
    "♫ Band spielt mit: {tracks}": ("♫ Le groupe accompagne : {tracks}", "♫ الفرقة تعزف معك: {tracks}"),
    "♫ Band verfügbar ({tracks}) – mit „♫ Band“ oder B einschalten.":
        ("♫ Groupe disponible ({tracks}) – activez-le avec « ♫ Groupe » ou B.",
         "♫ الفرقة متاحة ({tracks}) – شغّلها بزر «♫ الفرقة» أو B."),
    "Für den Band-Modus „{file}“ bitte erneut importieren.": ("Réimportez « {file} » pour utiliser le mode groupe.",
                                                             "أعد استيراد «{file}» لاستخدام وضع الفرقة."),
    # Statistik Fingerübungen
    "Alle aufgezeichneten Fingerübungen und Bestwerte löschen?":
        ("Effacer tous les exercices enregistrés et les records ?", "حذف كل التمارين المسجّلة وأفضل النتائج؟"),
    "Alle Übungen": ("Tous les exercices", "كل التمارين"),
    "{n} Durchgänge · {min} min geübt · Ø Noten {np} % · Ø Rhythmus {rp} %":
        ("{n} tours · {min} min de pratique · notes moy. {np} % · rythme moy. {rp} %",
         "{n} جولة · {min} دقيقة تدريب · متوسط النوتات {np} % · متوسط الإيقاع {rp} %"),
    "Jeder abgeschlossene Durchgang in den Fingerübungen wird hier aufgezeichnet.":
        ("Chaque tour terminé des exercices de doigts est enregistré ici.",
         "تُسجَّل هنا كل جولة مكتملة من تمارين الأصابع."),
    "Fortschritt": ("Progression", "التقدّم"),
    "Noten": ("Notes", "النوتات"),
    "Noch keine Durchgänge aufgezeichnet.": ("Aucun tour enregistré pour l'instant.", "لم تُسجَّل أي جولة بعد."),
    "Sauber gespielt je Saite": ("Joué proprement par corde", "العزف النظيف لكل وتر"),
    "Saite {n}": ("Corde {n}", "الوتر {n}"),
    "richtiger Ton und Timing mindestens „OK“": ("note juste et timing au moins « OK »",
                                                 "نوتة صحيحة وتوقيت «مقبول» على الأقل"),
    "Deine Übungen": ("Vos exercices", "تمارينك"),
    "Ø = letzte 5 Durchgänge · Bestes Tempo = mit Note B oder besser · Zeile anklicken = filtern":
        ("moy. = 5 derniers tours · meilleur tempo = avec la note B ou mieux · cliquez sur une ligne pour filtrer",
         "المتوسط = آخر 5 جولات · أفضل سرعة = بتقدير B أو أفضل · انقر على سطر للتصفية"),
    "Übung": ("Exercice", "التمرين"),
    "Durchgänge": ("Tours", "الجولات"),
    "Zuletzt": ("Dernier", "الأخير"),
    "Bestes Tempo": ("Meilleur tempo", "أفضل سرعة"),
    "Bestwert": ("Record", "أفضل نتيجة"),
    "Ø Noten": ("Notes moy.", "متوسط النوتات"),
    "Ø Rhythmus": ("Rythme moy.", "متوسط الإيقاع"),
    "Timing": ("Timing", "التوقيت"),
    "Noch keine Daten. Spiele eine Übung bis zum Ende, dann erscheint sie hier.":
        ("Pas encore de données. Jouez un exercice jusqu'au bout et il apparaîtra ici.",
         "لا توجد بيانات بعد. اعزف تمرينًا حتى النهاية وسيظهر هنا."),
    # Optionen
    "Audio-Eingang": ("Entrée audio", "الإدخال الصوتي"),
    "Treiber / API:": ("Pilote / API :", "برنامج التشغيل / API:"),
    "Geräteliste aktualisieren": ("Actualiser la liste des périphériques", "تحديث قائمة الأجهزة"),
    "Eingangsgerät:": ("Périphérique d'entrée :", "جهاز الإدخال:"),
    "Kanal:": ("Canal :", "القناة:"),
    "Kanal {n}": ("Canal {n}", "القناة {n}"),
    "Pegel:": ("Niveau :", "المستوى:"),
    "Empfindlichkeit\n(Rauschschwelle):": ("Sensibilité\n(seuil de bruit) :", "الحساسية\n(عتبة الضوضاء):"),
    "Klick-Ausgabe\n(Fingerübungen):": ("Sortie du clic\n(exercices) :", "مخرج النقرة\n(التمارين):"),
    "Standard": ("Par défaut", "افتراضي"),
    "Tiefster Ton:": ("Note la plus grave :", "أخفض نوتة:"),
    "Höchster Ton:": ("Note la plus aiguë :", "أعلى نوتة:"),
    "Vorzeichen:": ("Altérations :", "العلامات العارضة:"),
    "Nur Stammtöne": ("Notes naturelles uniquement", "النوتات الطبيعية فقط"),
    "♯ und ♭": ("♯ et ♭", "♯ و ♭"),
    "Anzeige:": ("Affichage :", "العرض:"),
    "Notenname": ("Nom de la note", "اسم النوتة"),
    "Notenschrift": ("Partition", "التدوين الموسيقي"),
    "Beides": ("Les deux", "كلاهما"),
    "Exakte Oktave muss getroffen werden": ("Octave exacte exigée", "يجب إصابة الأوكتاف الدقيق"),
    "Oktavzahl beim Notennamen anzeigen": ("Afficher le numéro d'octave avec le nom de la note",
                                           "إظهار رقم الأوكتاف مع اسم النوتة"),
    "Griffpositionen als Hilfe anzeigen": ("Afficher les positions sur le manche comme aide",
                                           "إظهار مواضع الأصابع كمساعدة"),
    "Schwere Noten\nbevorzugen:": ("Privilégier les\nnotes difficiles :", "تفضيل النوتات\nالصعبة:"),
    "Aus (reiner Zufall)": ("Désactivé (pur hasard)", "إيقاف (عشوائي تمامًا)"),
    "Normal": ("Normal", "عادي"),
    "Stark": ("Fort", "قوي"),
    "Allgemein": ("Général", "عام"),
    "Sprache:": ("Langue :", "اللغة:"),
    "Notennamen:": ("Noms des notes :", "أسماء النوتات:"),
    "International (… A B C)": ("International (… A B C)", "دولي (… A B C)"),
    "Deutsch (… A H C, Fis, Es)": ("Allemand (… A H C, Fis, Es)", "ألماني (… A H C, Fis, Es)"),
    "Kammerton A4:": ("Diapason A4 :", "النغمة المرجعية A4:"),
    "Erkennung": ("Détection", "الاكتشاف"),
    "Toleranz:": ("Tolérance :", "التسامح:"),
    "Haltezeit:": ("Durée de maintien :", "مدة الثبات:"),
    "Toleranz = wie genau die Note gestimmt sein muss.\n"
    "Haltezeit = wie lange der Ton stabil klingen muss.\n"
    "Einstellungen werden automatisch gespeichert.":
        ("Tolérance = précision requise pour la justesse de la note.\n"
         "Durée de maintien = combien de temps la note doit sonner de façon stable.\n"
         "Les réglages sont enregistrés automatiquement.",
         "التسامح = مدى دقة ضبط النوتة المطلوبة.\n"
         "مدة الثبات = المدة التي يجب أن تبقى فيها النغمة مستقرة.\n"
         "تُحفظ الإعدادات تلقائيًا."),
    "Kein Audio-Eingang gefunden. Bitte Mikrofon / Interface anschließen und "
    "„Geräteliste aktualisieren“ klicken.":
        ("Aucune entrée audio trouvée. Branchez un micro / une interface et cliquez sur "
         "« Actualiser la liste des périphériques ».",
         "لم يتم العثور على إدخال صوتي. يرجى توصيل ميكروفون / واجهة صوت والنقر على «تحديث قائمة الأجهزة»."),
    "   (leere {n}. Saite)": ("   (corde {n} à vide)", "   (الوتر {n} مفتوحًا)"),
    "   (12. Bund, hohe E-Saite)": ("   (12e case, corde de mi aigu)", "   (الدستان 12، وتر E الحاد)"),
    "   (24. Bund, hohe E-Saite)": ("   (24e case, corde de mi aigu)", "   (الدستان 24، وتر E الحاد)"),
    "{db} dB  (gelbe Linie im Pegel)": ("{db} dB  (ligne jaune dans le vumètre)",
                                         "‪{db} dB‬  (الخط الأصفر في مقياس المستوى)"),
    "± {n} Cent": ("± {n} cents", "± {n} سنت"),
    "✓ Aktiv: {name}  ·  {api}  ·  Kanal {ch}  ·  {sr} Hz": ("✓ Actif : {name}  ·  {api}  ·  Canal {ch}  ·  {sr} Hz",
                                                              "✓ نشط: {name}  ·  {api}  ·  القناة {ch}  ·  {sr} Hz"),
    "✗ Gerät konnte nicht geöffnet werden: {err}\nTipp: anderen Treiber (z. B. MME) oder anderes Gerät wählen. "
    "Unter Windows-Einstellungen › Datenschutz › Mikrofon den Zugriff für Desktop-Apps erlauben.":
        ("✗ Impossible d'ouvrir le périphérique : {err}\nAstuce : choisissez un autre pilote (p. ex. MME) ou un autre "
         "périphérique. Dans Paramètres Windows › Confidentialité › Microphone, autorisez l'accès aux applications "
         "de bureau.",
         "✗ تعذّر فتح الجهاز: {err}\nنصيحة: اختر برنامج تشغيل آخر (مثل MME) أو جهازًا آخر. "
         "في إعدادات Windows › الخصوصية › الميكروفون، اسمح بالوصول لتطبيقات سطح المكتب."),
}
TRANSLATIONS = {"en": {de: en for de, en, _pt in _TEXTS}, "pt": {de: pt for de, _en, pt in _TEXTS},
                "fr": {de: v[0] for de, v in _TEXTS_FR_AR.items()}, "ar": {de: v[1] for de, v in _TEXTS_FR_AR.items()}}

# Teile der Stimmungsnamen (die Saitennamen in Klammern bleiben)
_TUNING_WORDS = {
    "en": [("Halbton tiefer", "Half step down"), ("Ganzton tiefer", "Whole step down"),
           ("7-saitig", "7-string"), ("8-saitig", "8-string")],
    "pt": [("Halbton tiefer", "Meio tom abaixo"), ("Ganzton tiefer", "Um tom abaixo"),
           ("7-saitig", "7 cordas"), ("8-saitig", "8 cordas"), ("Standard", "Padrão")],
    "fr": [("Halbton tiefer", "Un demi-ton plus bas"), ("Ganzton tiefer", "Un ton plus bas"),
           ("7-saitig", "7 cordes"), ("8-saitig", "8 cordes")],
    "ar": [("Halbton tiefer", "أخفض بنصف تون"), ("Ganzton tiefer", "أخفض بتون كامل"),
           ("7-saitig", "7 أوتار"), ("8-saitig", "8 أوتار"), ("Standard", "قياسي")],
}


def tr(text, _prefix="", **kw):
    """Übersetzt einen (deutschen) Text in die aktuelle Sprache; Platzhalter werden mit kw gefüllt.
    _prefix wird vorangestellt (bei Rechts-nach-links-Sprachen innerhalb derselben Einbettung)."""
    s = TRANSLATIONS.get(LANG, {}).get(text, text)
    if kw:
        s = s.format(**kw)
    s = _prefix + s
    if LANG in RTL_LANGS and s:
        s = "\n".join(rtl_line(line) for line in s.split("\n"))
    return s


# Zeichen, die Segoe UI nicht enthält: Tk zeichnet sie mit einer Ersatzschrift als eigenes Stück
_FALLBACK_SYMBOLS = set("▶■♫✓✗✕♯♭")


def rtl_line(line):
    """Eine Zeile Rechts-nach-links-Text für Tk aufbereiten. Tk zeichnet jede Zeile als Links-nach-rechts-
    Absatz und Symbole aus einer Ersatzschrift als eigene Stücke, die es von links nach rechts aneinanderreiht.
    Darum: an solchen Symbolen zerlegen, jedes Textstück in eine RTL-Einbettung setzen und die Stücke in
    umgekehrter Reihenfolge ausgeben – so liest sich die Zeile von rechts nach links richtig."""
    if not line.strip():
        return line
    segs, cur, cur_sym = [], "", None
    for ch in line:
        sym = ch in _FALLBACK_SYMBOLS
        if cur and sym != cur_sym:
            segs.append((cur, cur_sym))
            cur = ""
        cur += ch
        cur_sym = sym
    segs.append((cur, cur_sym))
    return "".join(seg if sym or not seg.strip() else "‫" + seg + "‬" for seg, sym in reversed(segs))


def set_language(lang):
    global LANG
    LANG = lang if lang in LANGUAGES else "de"


def fmt_int(n):
    """Ganzzahl mit Tausendertrennzeichen (Englisch 1,234 – sonst 1.234)."""
    s = f"{int(n):,}"
    if LANG in ("en", "ar"):
        return s
    return s.replace(",", " " if LANG == "fr" else ".")


def tuning_label(key):
    for de, other in _TUNING_WORDS.get(LANG, []):
        key = key.replace(de, other)
    return key


def tuning_from_label(label):
    return next((k for k in TUNINGS if tuning_label(k) == label), label)


# ----------------------------------------------------------------------------------------------
# Einstellungen
# ----------------------------------------------------------------------------------------------
DEFAULTS = {
    "hostapi": None,
    "device": None,
    "channel": 0,
    "gate_db": -50.0,
    "a4": 440.0,
    "naming": "international",
    "accidentals": "both",  # none / sharp / flat / both
    "low": 40,  # E2
    "high": 76,  # E5
    "exact_octave": False,
    "display": "both",  # name / staff / both
    "show_octave": True,
    "show_positions": False,
    "tolerance": 40,
    "hold_ms": 150,
    "tuning": "Standard (E A D G B E)",
    "focus": "normal",  # off / normal / strong  (schwere Noten bevorzugen)
    # Fingerübungen
    "ex_kind": "chromatic",
    "ex_bpm": 80,
    "ex_npb": 2,  # Noten pro Schlag
    "ex_start_fret": 1,
    "ex_reps": 1,
    "ex_click": True,
    "ex_click_vol": 0.6,
    "ex_band": False,  # Band-Modus: übrige Guitar-Pro-Spuren mitspielen
    "ex_band_vol": 0.7,
    "latency_ms": 0.0,
    "latency_calibrated": False,
    "out_device": "",  # Klick-Ausgabe ("" = Standard)
    "language": "de",  # de / en / pt
    "gp_dir": "",  # letzter Ordner beim Guitar-Pro-Import
    "stats_mode": "notes",  # Statistik: notes / exercise
}


def load_settings():
    s = dict(DEFAULTS)
    try:
        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        for k in DEFAULTS:
            if k in data:
                s[k] = data[k]
    except Exception:
        pass
    if s["tuning"] not in TUNINGS:
        s["tuning"] = DEFAULTS["tuning"]
    if s["language"] not in LANGUAGES:
        s["language"] = DEFAULTS["language"]
    return s


def save_settings(s):
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        with open(CONFIG_FILE, "w", encoding="utf-8") as f:
            json.dump(s, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


# ----------------------------------------------------------------------------------------------
# Lernverlauf: merkt sich, welche Noten schwerfallen
# ----------------------------------------------------------------------------------------------
HISTORY_FILE = os.path.join(CONFIG_DIR, "history.json")
FOCUS_STRENGTH = {"off": 0.0, "normal": 4.0, "strong": 10.0}
SKIP_PENALTY_S = 12.0


def clamp01(v):
    return max(0.0, min(1.0, v))


class NoteHistory:
    """Pro MIDI-Note: Versuche, Treffer, Übersprungen, Fehlgriffe und gleitende Mittelwerte
    (neuere Versuche zählen stärker, damit Fortschritt sichtbar wird)."""
    ALPHA = 0.3

    def __init__(self):
        self.data = {}
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict):
                self.data = {str(k): v for k, v in raw.items() if isinstance(v, dict)}
        except Exception:
            pass

    def save(self):
        try:
            os.makedirs(CONFIG_DIR, exist_ok=True)
            tmp = HISTORY_FILE + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=1)
            os.replace(tmp, HISTORY_FILE)
        except Exception:
            pass

    def reset(self):
        self.data = {}
        self.save()

    def entry(self, midi):
        return self.data.get(str(midi))

    def record(self, midi, seconds, skipped, wrong):
        e = self.data.setdefault(str(midi), {"n": 0, "ok": 0, "skip": 0, "wrong": 0, "tsum": 0.0,
                                             "et": 0.0, "es": 0.0, "ew": 0.0})
        a = self.ALPHA if e["n"] else 1.0
        t = SKIP_PENALTY_S if skipped else min(seconds, SKIP_PENALTY_S)
        e["n"] += 1
        e["wrong"] += wrong
        if skipped:
            e["skip"] += 1
        else:
            e["ok"] += 1
            e["tsum"] += seconds
        e["et"] += a * (t - e["et"])
        e["es"] += a * ((1.0 if skipped else 0.0) - e["es"])
        e["ew"] += a * (wrong - e["ew"])
        self.save()

    def difficulty(self, midi):
        """0 (leicht) .. 1 (schwer); None = noch nie geübt."""
        e = self.entry(midi)
        if not e or not e.get("n"):
            return None
        d = 0.5 * clamp01((e["et"] - 1.0) / 5.0) + 0.3 * clamp01(e["es"]) + 0.2 * clamp01(e["ew"] / 2.0)
        conf = min(1.0, e["n"] / 3.0)  # bei wenigen Versuchen Richtung Mitte ziehen
        return 0.5 * (1.0 - conf) + d * conf

    def weight(self, midi, focus):
        d = self.difficulty(midi)
        return 1.0 + (0.5 if d is None else d) * FOCUS_STRENGTH.get(focus, 4.0)


# ----------------------------------------------------------------------------------------------
# Hilfsfunktionen für Canvas
# ----------------------------------------------------------------------------------------------
def font_px(size, weight="normal", family="Segoe UI"):
    return (family, -max(6, int(size)), weight)


def blend(fg, bg, alpha):
    """Mischt zwei Hex-Farben (alpha = Deckkraft von fg) – simuliert Transparenz auf dem Canvas."""
    f = [int(fg[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(bg[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(fv * alpha + bv * (1 - alpha)):02x}" for fv, bv in zip(f, b))


def draw_check(c, cx, cy, r):
    c.create_oval(cx - r, cy - r, cx + r, cy + r, fill=GREEN, outline="")
    pts = [cx - 0.48 * r, cy + 0.02 * r, cx - 0.12 * r, cy + 0.36 * r, cx + 0.5 * r, cy - 0.34 * r]
    c.create_line(*pts, fill="white", width=max(3, r * 0.2), capstyle="round", joinstyle="round")


# ----------------------------------------------------------------------------------------------
# Notentrainer
# ----------------------------------------------------------------------------------------------
class TrainerView:
    def __init__(self, app, parent):
        self.app = app
        self.frame = ttk.Frame(parent)

        self.canvas = tk.Canvas(self.frame, bg=PANEL, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=16, pady=(16, 8))
        self.canvas.bind("<Configure>", lambda e: self.redraw())

        info = ttk.Frame(self.frame)
        info.pack(fill="x", padx=16)
        ttk.Label(info, text=tr("Erkannt:"), style="Muted.TLabel").pack(side="left")
        self.detect_lbl = tk.Label(info, text="—", bg=BG, fg=MUTED, font=("Segoe UI", 14, "bold"), width=12, anchor="w")
        self.detect_lbl.pack(side="left", padx=(6, 0))
        self.level = tk.Canvas(info, width=140, height=10, bg=PANEL, highlightthickness=0)
        self.level.pack(side="left", padx=(4, 0))
        self.stats_lbl = ttk.Label(info, text="", style="Muted.TLabel")
        self.stats_lbl.pack(side="right")

        btns = ttk.Frame(self.frame)
        btns.pack(fill="x", padx=16, pady=(8, 16))
        ttk.Button(btns, text=tr("Überspringen  (Leertaste)"), command=self.skip, style="Accent.TButton").pack(side="left")
        self.pause_btn = ttk.Button(btns, text=tr("Start  (P)"), command=self.toggle_pause)
        self.pause_btn.pack(side="left", padx=8)
        ttk.Button(btns, text=tr("Sitzung zurücksetzen"), command=self.reset_stats).pack(side="left")
        self.hint_lbl = ttk.Label(btns, text="", style="Muted.TLabel")
        self.hint_lbl.pack(side="right")

        self.target = None  # (midi, spelling)
        self.prev_target = None
        self.wrong_notes = set()
        self.wrong_cand = None
        self.wrong_start = 0.0
        self.state = "wait"
        self.match_start = None
        self.success_until = 0.0
        self.paused = True  # Start im Pausemodus – erst der Play-Button startet
        self.pause_start = time.monotonic()
        self.shown_at = self.pause_start
        self.btn_hover = False
        self.started = False
        self.canvas.tag_bind("playbtn", "<Button-1>", lambda e: self.toggle_pause())
        self.canvas.tag_bind("playbtn", "<Enter>", lambda e: self.set_btn_hover(True))
        self.canvas.tag_bind("playbtn", "<Leave>", lambda e: self.set_btn_hover(False))
        self.reset_stats(new=False)
        self.new_note()

    # --- Logik ---------------------------------------------------------------------------------
    def pool(self):
        s = self.app.settings
        lo, hi = sorted((int(s["low"]), int(s["high"])))
        notes = list(range(lo, hi + 1))
        if s["accidentals"] == "none":
            nat = [m for m in notes if m % 12 not in BLACK_KEYS]
            notes = nat or notes
        return notes

    def new_note(self):
        s = self.app.settings
        pool = self.pool()
        self.prev_target = self.target[0] if self.target is not None else None
        if self.target is not None and len({m % 12 for m in pool}) > 1:
            pool = [m for m in pool if m % 12 != self.target[0] % 12]
        weights = [self.app.history.weight(m, s["focus"]) for m in pool]
        midi = random.choices(pool, weights=weights)[0]
        spelling = "sharp"
        if midi % 12 in BLACK_KEYS:
            acc = s["accidentals"]
            spelling = acc if acc in ("sharp", "flat") else random.choice(("sharp", "flat"))
        self.target = (midi, spelling)
        self.state = "wait"
        self.match_start = None
        self.wrong_notes = set()
        self.wrong_cand = None
        self.wrong_start = 0.0
        self.shown_at = time.monotonic()
        if self.paused:
            self.pause_start = self.shown_at
        self.redraw()

    def settings_changed(self):
        if self.target is None or self.target[0] not in self.pool():
            self.new_note()
        else:
            midi, spelling = self.target
            acc = self.app.settings["accidentals"]
            if midi % 12 in BLACK_KEYS and acc in ("sharp", "flat"):
                self.target = (midi, acc)
            self.redraw()

    def skip(self):
        if self.state == "success":
            return
        self.skipped += 1
        self.streak = 0
        if not self.paused:
            self.app.history.record(self.target[0], time.monotonic() - self.shown_at, True, len(self.wrong_notes))
        self.new_note()
        self.update_stats()

    def toggle_pause(self):
        now = time.monotonic()
        if self.paused:
            self.paused = False
            self.started = True
            self.shown_at += now - self.pause_start
            self.pause_btn.configure(text=tr("Pause  (P)"))
        else:
            self.paused = True
            self.pause_start = now
            self.match_start = None
            self.pause_btn.configure(text=tr("Weiter  (P)"))
        self.btn_hover = False
        self.canvas.configure(cursor="")
        self.redraw()

    def set_btn_hover(self, on):
        self.btn_hover = on
        self.canvas.configure(cursor="hand2" if on else "")
        self.style_play_button()

    def style_play_button(self):
        """Farben des Overlay-Buttons je nach Zustand/Hover setzen (ohne Neuzeichnen)."""
        c, hov = self.canvas, self.btn_hover
        if self.paused:
            c.itemconfigure("playbtn_bg", fill=blend(GREEN, "#ffffff", 0.8) if hov else GREEN)
            c.itemconfigure("playbtn_fg", fill="white")
        else:
            a = 0.75 if hov else 0.4
            c.itemconfigure("playbtn_bg", fill=blend(RED, PANEL, a), outline=blend(RED, PANEL, min(1.0, a + 0.25)))
            c.itemconfigure("playbtn_fg", fill="white" if hov else blend("#ffffff", PANEL, 0.75))

    def reset_stats(self, new=True):
        self.correct = 0
        self.skipped = 0
        self.streak = 0
        self.best_streak = 0
        self.times = []
        self.update_stats()

    def update_stats(self):
        avg = f"{sum(self.times) / len(self.times):.1f} s" if self.times else "–"
        self.stats_lbl.configure(
            text=tr("Richtig: {correct}    Übersprungen: {skipped}    Serie: {streak} (beste {best})    Ø Zeit: {avg}",
                    correct=self.correct, skipped=self.skipped, streak=self.streak, best=self.best_streak, avg=avg))

    def update(self, freq, level_db, now):
        self.draw_level(level_db)
        s = self.app.settings
        if self.paused:
            return
        if self.state == "success":
            if now >= self.success_until:
                self.new_note()
            return
        if freq is None:
            self.match_start = None
            self.wrong_cand = None
            self.detect_lbl.configure(text="—", fg=MUTED)
            return

        m = freq_to_midi(freq, s["a4"])
        n = int(round(m))
        cents = (m - n) * 100.0
        target = self.target[0]
        pitch_ok = (n == target) if s["exact_octave"] else (n % 12 == target % 12)
        ok = pitch_ok and abs(cents) <= s["tolerance"]
        spelling = self.target[1] if n % 12 == target % 12 else "sharp"
        self.detect_lbl.configure(text=f"{full_name(n, s['naming'], spelling)}  {cents:+.0f}¢",
                                  fg=GREEN if ok else ORANGE)
        if ok:
            if self.match_start is None:
                self.match_start = now
            elif (now - self.match_start) * 1000.0 >= s["hold_ms"]:
                self.success(now)
        else:
            self.match_start = None
            self.track_wrong(n, pitch_ok, now)

    def track_wrong(self, n, pitch_ok, now):
        """Zählt deutlich gespielte falsche Noten (nicht das Nachklingen der vorherigen Note)."""
        prev_ringing = self.prev_target is not None and n % 12 == self.prev_target % 12
        if pitch_ok or prev_ringing or now - self.shown_at < 0.5:
            self.wrong_cand = None
            return
        if self.wrong_cand != n:
            self.wrong_cand, self.wrong_start = n, now
        elif (now - self.wrong_start) * 1000.0 >= max(250, self.app.settings["hold_ms"]):
            self.wrong_notes.add(n)

    def success(self, now):
        self.state = "success"
        self.success_until = now + 0.9
        self.correct += 1
        self.streak += 1
        self.best_streak = max(self.best_streak, self.streak)
        self.times.append(now - self.shown_at)
        self.app.history.record(self.target[0], now - self.shown_at, False, len(self.wrong_notes))
        self.update_stats()
        self.redraw()

    # --- Zeichnen ------------------------------------------------------------------------------
    def draw_level(self, db):
        c = self.level
        c.delete("all")
        w, h = int(c["width"]), int(c["height"])
        frac = max(0.0, min(1.0, (db + 80.0) / 80.0))
        gate = max(0.0, min(1.0, (self.app.settings["gate_db"] + 80.0) / 80.0))
        col = GREEN if db >= self.app.settings["gate_db"] else MUTED
        c.create_rectangle(0, 0, w * frac, h, fill=col, outline="")
        c.create_line(w * gate, 0, w * gate, h, fill=YELLOW, width=2)

    def redraw(self):
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 50 or h < 50 or self.target is None:
            return
        s = self.app.settings
        midi, spelling = self.target
        disp = s["display"]
        bottom_reserved = h * 0.12 if s["show_positions"] else 0
        area_h = h - bottom_reserved
        if disp == "both":
            self.draw_staff(0, 0, w * 0.55, area_h, midi, spelling)
            self.draw_name(w * 0.5, 0, w, area_h, midi, spelling)
        elif disp == "staff":
            self.draw_staff(0, 0, w, area_h, midi, spelling)
        else:
            self.draw_name(0, 0, w, area_h, midi, spelling)

        if s["show_positions"]:
            c.create_text(w / 2, h - bottom_reserved / 2, text=self.positions_text(midi),
                          fill=MUTED, font=font_px(min(h * 0.045, w * 0.022)))

        if self.state == "success":
            r = min(w, h) * 0.12
            c.create_rectangle(3, 3, w - 3, h - 3, outline=GREEN, width=6)
            draw_check(c, w - r - 24, r + 24, r)
        if self.paused:
            c.create_rectangle(0, 0, w, h, fill=BG, stipple="gray50", outline="")
        self.draw_play_button(w, h)

        lo, hi = sorted((int(s["low"]), int(s["high"])))
        mode = tr("exakte Oktave") if s["exact_octave"] else tr("beliebige Oktave")
        self.hint_lbl.configure(
            text=tr("Bereich {lo} – {hi}  ·  {mode}", lo=full_name(lo, s["naming"]), hi=full_name(hi, s["naming"]),
                    mode=mode))

    def draw_play_button(self, w, h):
        """Pausiert: großer grüner Play-Button in der Mitte.
        Läuft: kleiner, rot-transparenter Pause-Button oben links."""
        c = self.canvas
        if self.paused:
            r = min(w, h) * 0.16
            cx, cy = w / 2, h / 2
            c.create_oval(cx - r, cy - r, cx + r, cy + r, outline="", tags=("playbtn", "playbtn_bg"))
            tri = r * 0.48
            c.create_polygon(cx - tri * 0.6, cy - tri, cx - tri * 0.6, cy + tri, cx + tri * 1.0, cy,
                             outline="", tags=("playbtn", "playbtn_fg"))
            if self.started:
                label = tr("Pausiert – klicken oder P zum Fortsetzen")
            else:
                label = tr("Klicken oder P zum Starten")
            c.create_text(cx, cy + r + max(18, h * 0.05), text=label, fill=FG,
                          font=font_px(max(12, min(h * 0.035, w * 0.03)), "bold"))
        else:
            r = max(18, min(w, h) * 0.06)
            cx, cy = r + 16, r + 16
            c.create_oval(cx - r, cy - r, cx + r, cy + r, width=2, tags=("playbtn", "playbtn_bg"))
            bw, bh, gap = r * 0.18, r * 0.5, r * 0.16
            for x in (cx - gap - bw, cx + gap):
                c.create_rectangle(x, cy - bh, x + bw, cy + bh, outline="", tags=("playbtn", "playbtn_fg"))
        self.style_play_button()

    def positions_text(self, midi):
        s = self.app.settings
        tuning = TUNINGS[s["tuning"]]
        parts = []
        for i, open_midi in enumerate(tuning):
            fret = midi - open_midi
            if 0 <= fret <= 19:
                string_no = len(tuning) - i
                parts.append(tr("Saite {n}: leer", n=string_no) if fret == 0 else tr("Saite {n}: Bund {f}", n=string_no, f=fret))
        return "   ·   ".join(parts) if parts else tr("Außerhalb des Griffbretts")

    def draw_staff(self, x0, y0, x1, y1, midi, spelling):
        c = self.canvas
        aw, ah = x1 - x0, y1 - y0
        gap = min(ah / 20.0, aw / 13.0)
        half = gap / 2.0
        staff_w = min(aw * 0.82, gap * 11)
        sx0 = x0 + (aw - staff_w) / 2.0
        sx1 = sx0 + staff_w
        ymid = y0 + ah * 0.56

        def y_of(step):  # step 0 = unterste Linie (E4 notiert)
            return ymid - (step - 4) * half

        for i in range(5):
            y = y_of(2 * i)
            c.create_line(sx0, y, sx1, y, fill=FG, width=max(1, gap * 0.08))

        # Violinschlüssel mit 8 darunter (Gitarre klingt eine Oktave tiefer als notiert)
        clef_x = sx0 + gap * 1.5
        c.create_text(clef_x, y_of(3.2), text="\U0001D11E", fill=FG,
                      font=font_px(gap * 6.4, family="Segoe UI Symbol"))
        c.create_text(clef_x - gap * 0.1, y_of(-5.2), text="8", fill=FG, font=font_px(gap * 1.1, "bold"))

        letter, acc = SPELL[spelling][midi % 12]
        written_oct = midi // 12  # = Oktave + 1
        step = written_oct * 7 + letter - (4 * 7 + 2)
        nx = sx0 + staff_w * 0.62
        ny = y_of(step)
        lw = max(1, gap * 0.08)

        s = -2
        while s >= step:
            c.create_line(nx - gap * 1.2, y_of(s), nx + gap * 1.2, y_of(s), fill=FG, width=lw)
            s -= 2
        s = 10
        while s <= step:
            c.create_line(nx - gap * 1.2, y_of(s), nx + gap * 1.2, y_of(s), fill=FG, width=lw)
            s += 2

        # Ganze Note
        rx, ry = gap * 0.78, gap * 0.52
        c.create_oval(nx - rx, ny - ry, nx + rx, ny + ry, fill=FG, outline=FG)
        irx, iry = gap * 0.36, gap * 0.3
        c.create_polygon(
            *self._ellipse_pts(nx, ny, irx, iry, -0.6), fill=PANEL, outline="", smooth=True)

        if acc != 0:
            sym = "♯" if acc > 0 else "♭"
            dy = 0 if acc > 0 else -gap * 0.35
            c.create_text(nx - gap * 1.9, ny + dy, text=sym, fill=FG,
                          font=font_px(gap * 2.9, family="Segoe UI Symbol"))

    @staticmethod
    def _ellipse_pts(cx, cy, rx, ry, angle, n=16):
        pts = []
        ca, sa = math.cos(angle), math.sin(angle)
        for k in range(n):
            t = 2 * math.pi * k / n
            x, y = rx * math.cos(t), ry * math.sin(t)
            pts += [cx + x * ca - y * sa, cy + x * sa + y * ca]
        return pts

    def draw_name(self, x0, y0, x1, y1, midi, spelling):
        c = self.canvas
        s = self.app.settings
        name = note_name(midi, s["naming"], spelling)
        aw, ah = x1 - x0, y1 - y0
        size = min(ah * 0.5, aw / (len(name) * 0.75 + 0.9))
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        t = c.create_text(cx, cy, text=name, fill=FG, font=font_px(size, "bold"))
        if s["show_octave"]:
            bx0, by0, bx1, by1 = c.bbox(t)
            o = c.create_text(bx1 + size * 0.02, by1 - size * 0.18, text=str(note_octave(midi)),
                              fill=MUTED, font=font_px(size * 0.42, "bold"), anchor="sw")
            ox0, _, ox1, _ = c.bbox(o)
            shift = -(ox1 - ox0) / 2
            c.move(t, shift, 0)
            c.move(o, shift, 0)


# ----------------------------------------------------------------------------------------------
# Stimmgerät
# ----------------------------------------------------------------------------------------------
class TunerView:
    def __init__(self, app, parent):
        self.app = app
        self.frame = ttk.Frame(parent)

        top = ttk.Frame(self.frame)
        top.pack(fill="x", padx=16, pady=(16, 0))
        ttk.Label(top, text=tr("Stimmung:")).pack(side="left")
        self.tuning_var = tk.StringVar(value=tuning_label(app.settings["tuning"]))
        cb = ttk.Combobox(top, textvariable=self.tuning_var, values=[tuning_label(k) for k in TUNINGS],
                          state="readonly", width=44)
        cb.pack(side="left", padx=8)
        cb.bind("<<ComboboxSelected>>", self.on_tuning)
        self.a4_lbl = ttk.Label(top, text="", style="Muted.TLabel")
        self.a4_lbl.pack(side="right")

        self.canvas = tk.Canvas(self.frame, bg=PANEL, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=16, pady=12)

        self.strings_frame = tk.Frame(self.frame, bg=BG)
        self.strings_frame.pack(fill="x", padx=16, pady=(0, 16))
        self.string_lbls = []
        self.build_strings()

        self.disp_cents = 0.0
        self.last_seen = 0.0
        self.last = None  # (midi, cents, freq)
        self.hist = deque(maxlen=5)

    def on_tuning(self, _e=None):
        self.app.settings["tuning"] = tuning_from_label(self.tuning_var.get())
        self.app.save()
        self.build_strings()
        self.app.trainer.redraw()
        self.app.exercise.sync_tuning()

    def build_strings(self):
        for l in self.string_lbls:
            l.destroy()
        self.string_lbls = []
        s = self.app.settings
        for col in range(12):
            self.strings_frame.columnconfigure(col, weight=0)
        for i, m in enumerate(TUNINGS[s["tuning"]]):
            lbl = tk.Label(self.strings_frame, text="", bg=PANEL, fg=FG, font=("Segoe UI", 13, "bold"),
                           padx=4, pady=8, width=7)
            lbl.grid(row=0, column=i, padx=4, sticky="ew")
            self.strings_frame.columnconfigure(i, weight=1)
            self.string_lbls.append(lbl)
        self.update_strings(None)

    def update_strings(self, freq):
        s = self.app.settings
        tuning = TUNINGS[s["tuning"]]
        best, best_c = None, None
        if freq:
            for i, m in enumerate(tuning):
                cdev = 1200.0 * math.log2(freq / midi_to_freq(m, s["a4"]))
                if best_c is None or abs(cdev) < abs(best_c):
                    best, best_c = i, cdev
            if abs(best_c) > 350:
                best = None
        for i, (lbl, m) in enumerate(zip(self.string_lbls, tuning)):
            base = f"{len(tuning) - i}  ·  {full_name(m, s['naming'])}"
            if i == best:
                col = GREEN if abs(best_c) < 5 else YELLOW if abs(best_c) < 15 else RED
                arrow = "✓" if abs(best_c) < 5 else (tr("↑ höher") if best_c < 0 else tr("↓ tiefer"))
                lbl.configure(text=f"{base}\n{best_c:+.0f}¢ {arrow}", bg=col, fg="#111")
            else:
                lbl.configure(text=f"{base}\n ", bg=PANEL, fg=FG)

    def update(self, freq, level_db, now):
        s = self.app.settings
        self.a4_lbl.configure(text=tr("Kammerton A4 = {a4} Hz", a4=f"{s['a4']:.0f}"))
        if freq:
            self.hist.append(freq)
            f = float(np.median(self.hist))
            m = freq_to_midi(f, s["a4"])
            n = int(round(m))
            cents = (m - n) * 100.0
            if self.last is not None and self.last[0] != n:
                self.disp_cents = cents
            self.last = (n, cents, f)
            self.last_seen = now
        else:
            self.hist.clear()

        active = self.last is not None and now - self.last_seen < 1.5
        if active:
            n, cents, f = self.last
            self.disp_cents += (cents - self.disp_cents) * 0.35
        else:
            self.disp_cents += (0 - self.disp_cents) * 0.2
        self.draw(active, now - self.last_seen < 0.15)
        self.update_strings(self.last[2] if active else None)

    def draw(self, active, live):
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 50 or h < 50:
            return
        s = self.app.settings
        cx = w / 2
        R = min(w * 0.42, h * 0.56)
        cy = h * 0.96
        band = max(6, R * 0.07)

        def ang(cents):
            return 90.0 - max(-50, min(50, cents)) * 1.2

        for c1, c2, col in ((-50, -15, RED), (-15, -5, YELLOW), (-5, 5, GREEN), (5, 15, YELLOW), (15, 50, RED)):
            c.create_arc(cx - R, cy - R, cx + R, cy + R, start=ang(c2), extent=(c2 - c1) * 1.2,
                         style="arc", outline=col, width=band)
        for k in range(-50, 51, 10):
            a = math.radians(ang(k))
            r0, r1 = R - band * 1.4, R - band * (2.4 if k % 50 == 0 or k == 0 else 1.9)
            c.create_line(cx + r0 * math.cos(a), cy - r0 * math.sin(a), cx + r1 * math.cos(a),
                          cy - r1 * math.sin(a), fill=MUTED, width=2)
        for k in (-50, -25, 0, 25, 50):
            a = math.radians(ang(k))
            rr = R - band * 3.6
            c.create_text(cx + rr * math.cos(a), cy - rr * math.sin(a), text=f"{k:+d}" if k else "0",
                          fill=MUTED, font=font_px(R * 0.065))

        if active:
            n, cents, f = self.last
            col = GREEN if abs(cents) < 5 else YELLOW if abs(cents) < 15 else RED
            if not live:
                col = MUTED
            name_col = FG if live else MUTED
            t = c.create_text(cx, h * 0.17, text=note_name(n, s["naming"]), fill=name_col,
                              font=font_px(h * 0.22, "bold"))
            bb = c.bbox(t)
            o = c.create_text(bb[2] + 2, bb[3] - h * 0.04, text=str(note_octave(n)), fill=MUTED,
                              font=font_px(h * 0.08, "bold"), anchor="sw")
            ob = c.bbox(o)
            c.move(t, -(ob[2] - ob[0]) / 2, 0)
            c.move(o, -(ob[2] - ob[0]) / 2, 0)
            c.create_text(cx, h * 0.34, text=tr("{freq} Hz    {cents} Cent", freq=f"{f:.1f}", cents=f"{cents:+.0f}"), fill=col,
                          font=font_px(h * 0.05, "bold"))
            if abs(cents) < 5 and live:
                draw_check(c, cx + h * 0.32, h * 0.17, h * 0.06)
        else:
            col = MUTED
            c.create_text(cx, h * 0.17, text="—", fill=MUTED, font=font_px(h * 0.22, "bold"))
            c.create_text(cx, h * 0.34, text=tr("Spiele eine Saite an"), fill=MUTED, font=font_px(h * 0.045))

        a = math.radians(ang(self.disp_cents))
        L = R - band * 0.5
        c.create_line(cx, cy, cx + L * math.cos(a), cy - L * math.sin(a), fill=col if active else MUTED,
                      width=max(3, R * 0.018), capstyle="round")
        hub = R * 0.05
        c.create_oval(cx - hub, cy - hub, cx + hub, cy + hub, fill=FG, outline="")


# ----------------------------------------------------------------------------------------------
# Statistik
# ----------------------------------------------------------------------------------------------
def difficulty_color(d):
    if d is None:
        return BORDER
    return GREEN if d < 0.35 else YELLOW if d < 0.6 else RED


class StatsView:
    def __init__(self, app, parent):
        self.app = app
        self.frame = ttk.Frame(parent)
        self.mode = app.settings.get("stats_mode", "notes")  # notes / exercise
        self.filter = None  # Statistik-Gruppe der Fingerübungen oder None = alle
        top = ttk.Frame(self.frame)
        top.pack(fill="x", padx=16, pady=(16, 0))
        self.mode_btns = {}
        for mode, title in (("notes", "Notentrainer"), ("exercise", "Fingerübungen")):
            b = ttk.Button(top, text=tr(title), command=lambda m=mode: self.set_mode(m))
            b.pack(side="left", padx=(0, 6))
            self.mode_btns[mode] = b
        self.filter_lbl = ttk.Label(top, text=tr("Übung:"))
        self.filter_var = tk.StringVar()
        self.filter_cb = ttk.Combobox(top, textvariable=self.filter_var, state="readonly", width=44)
        self.filter_cb.bind("<<ComboboxSelected>>", lambda e: self.on_filter())
        ttk.Button(top, text=tr("Verlauf löschen"), command=self.reset).pack(side="right")
        self.info_lbl = ttk.Label(self.frame, text="", style="Muted.TLabel")
        self.info_lbl.pack(fill="x", padx=16, pady=(10, 0))
        self.canvas = tk.Canvas(self.frame, bg=PANEL, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=16, pady=(8, 16))
        self.canvas.bind("<Configure>", lambda e: self.redraw())
        self.group_names = {}
        self.set_mode(self.mode, save=False)

    def set_mode(self, mode, save=True):
        self.mode = mode
        for m, b in self.mode_btns.items():
            b.configure(style="Accent.TButton" if m == mode else "TButton")
        if mode == "exercise":
            self.filter_lbl.pack(side="left", padx=(24, 6))
            self.filter_cb.pack(side="left")
        else:
            self.filter_lbl.pack_forget()
            self.filter_cb.pack_forget()
        if save:
            self.app.settings["stats_mode"] = mode
            self.app.save_later()
        self.redraw()

    def on_filter(self):
        v = self.filter_var.get()
        self.filter = next((g for g, n in self.group_names.items() if n == v), None)
        self.redraw()

    def reset(self):
        from tkinter import messagebox
        if self.mode == "exercise":
            if messagebox.askyesno(tr("Verlauf löschen"),
                                   tr("Alle aufgezeichneten Fingerübungen und Bestwerte löschen?"), parent=self.frame):
                ex = self.app.exercise
                ex.runs = []
                save_ex_history(ex.runs)
                ex.scores = {}
                save_scores(ex.scores)
                ex.update_best_label()
                self.filter = None
                self.redraw()
            return
        if messagebox.askyesno(tr("Verlauf löschen"),
                               tr("Den gesamten Lernverlauf löschen?\nAlle Noten gelten danach wieder als ungeübt."),
                               parent=self.frame):
            self.app.history.reset()
            self.redraw()

    def redraw(self):
        if self.mode == "exercise":
            self.redraw_exercise()
        else:
            self.redraw_notes()

    # --- Fingerübungen ---------------------------------------------------------------------------
    def exercise_groups(self):
        """{Gruppe: {"runs": [...], "best": (Punkte, Note) | None, "best_bpm": int | None, "last": Datum}}"""
        ex = self.app.exercise
        groups = {}
        for r in ex.runs:
            g = groups.setdefault(r["group"], {"runs": [], "best": None, "best_bpm": None, "last": "", "name": None})
            g["runs"].append(r)
            g["name"] = r.get("name") or g["name"]
        for key, b in ex.scores.items():
            grp, bpm = ex_group_from_score_key(key)
            if grp is None:
                continue
            g = groups.setdefault(grp, {"runs": [], "best": None, "best_bpm": None, "last": "", "name": None})
            if g["best"] is None or b["score"] > g["best"][0]:
                g["best"] = (b["score"], b["grade"])
            if b["grade"] in ("S", "A", "B"):
                g["best_bpm"] = max(g["best_bpm"] or 0, bpm)
            g["last"] = max(g["last"], b.get("date", ""))
        for g in groups.values():
            for r in g["runs"]:
                if r["grade"] in ("S", "A", "B"):
                    g["best_bpm"] = max(g["best_bpm"] or 0, r["bpm"])
                if g["best"] is None or r["score"] > g["best"][0]:
                    g["best"] = (r["score"], r["grade"])
                g["last"] = max(g["last"], r["date"])
        return groups

    def redraw_exercise(self):
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        groups = self.exercise_groups()
        patterns = self.app.exercise.patterns
        order = sorted(groups, key=lambda g: groups[g]["last"], reverse=True)
        self.group_names = {g: ex_group_name(g, patterns, groups[g]["name"]) for g in order}
        if self.filter not in groups:
            self.filter = None
        all_lbl = tr("Alle Übungen")
        self.filter_cb.configure(values=[all_lbl] + [self.group_names[g] for g in order])
        self.filter_var.set(self.group_names[self.filter] if self.filter else all_lbl)

        runs = [r for r in self.app.exercise.runs if self.filter in (None, r["group"])]
        if runs:
            mins = sum(r.get("secs", 0) for r in runs) / 60.0
            self.info_lbl.configure(text=tr(
                "{n} Durchgänge · {min} min geübt · Ø Noten {np} % · Ø Rhythmus {rp} %", n=len(runs),
                min=f"{mins:.0f}", np=f"{sum(r['notes_pct'] for r in runs) / len(runs):.0f}",
                rp=f"{sum(r['rhythm_pct'] for r in runs) / len(runs):.0f}"))
        else:
            self.info_lbl.configure(text=tr("Jeder abgeschlossene Durchgang in den Fingerübungen wird hier aufgezeichnet."))
        if w < 100 or h < 100:
            return
        pad = 24
        fs = max(10, min(14, h * 0.022))
        top_h = h * 0.47

        # --- Fortschritt ---
        cx1 = w * 0.63
        c.create_text(pad, pad, text=tr("Fortschritt"), anchor="nw", fill=FG, font=font_px(fs * 1.3, "bold"))
        lx = cx1
        for col, txt in reversed(((GREEN, tr("Noten")), (ACCENT, tr("Rhythmus")))):
            t = c.create_text(lx, pad + fs * 0.7, text=txt, anchor="e", fill=MUTED, font=font_px(fs))
            bx0 = c.bbox(t)[0]
            c.create_line(bx0 - fs - 8, pad + fs * 0.7, bx0 - 6, pad + fs * 0.7, fill=col, width=3)
            lx = bx0 - fs - 22
        gx0, gx1 = pad + fs * 3, cx1
        gy0, gy1 = pad + fs * 3.2, top_h - fs * 2.2
        for v in (0, 25, 50, 75, 100):
            y = gy1 - (gy1 - gy0) * v / 100
            c.create_line(gx0, y, gx1, y, fill=PANEL2)
            c.create_text(gx0 - 6, y, text=f"{v} %", anchor="e", fill=MUTED, font=font_px(fs * 0.85))
        last = runs[-40:]
        if not last:
            c.create_text((gx0 + gx1) / 2, (gy0 + gy1) / 2, text=tr("Noch keine Durchgänge aufgezeichnet."),
                          fill=MUTED, font=font_px(fs * 1.1), width=gx1 - gx0 - 20)
        else:
            slot = (gx1 - gx0) / len(last)
            xs = [gx0 + slot * (i + 0.5) for i in range(len(last))]
            for key, col in (("notes_pct", GREEN), ("rhythm_pct", ACCENT)):
                pts = [(x, gy1 - (gy1 - gy0) * r[key] / 100) for x, r in zip(xs, last)]
                if len(pts) > 1:
                    c.create_line(*[v for pt in pts for v in pt], fill=col, width=2)
                rr = max(2.5, min(5, slot * 0.18))
                for x, y in pts:
                    c.create_oval(x - rr, y - rr, x + rr, y + rr, fill=col, outline="")
            step = max(1, int(math.ceil(fs * 3.2 / slot)))
            for i in range(len(last) - 1, -1, -step):
                c.create_text(xs[i], gy1 + 4, text=str(last[i]["bpm"]), anchor="n", fill=MUTED,
                              font=font_px(fs * 0.8))
            c.create_text(gx0, gy1 + fs * 1.4, text=f"BPM  ·  {fmt_date(last[0]['date'])}", anchor="nw",
                          fill=MUTED, font=font_px(fs * 0.8))
            c.create_text(gx1, gy1 + fs * 1.4, text=fmt_date(last[-1]["date"]), anchor="ne", fill=MUTED,
                          font=font_px(fs * 0.8))

        # --- Sauber gespielt je Saite ---
        sx0, sx1 = w * 0.68, w - pad
        c.create_text(sx0, pad, text=tr("Sauber gespielt je Saite"), anchor="nw", fill=FG,
                      font=font_px(fs * 1.3, "bold"))
        per_n, per_ok = {}, {}
        for r in runs:
            for k, (n, ok) in enumerate(zip(r.get("per_n", []), r.get("per_ok", []))):
                per_n[k] = per_n.get(k, 0) + n
                per_ok[k] = per_ok.get(k, 0) + ok
        strings = [k for k in sorted(per_n) if per_n[k]]
        if not strings:
            c.create_text((sx0 + sx1) / 2, (gy0 + gy1) / 2, text="–", fill=MUTED, font=font_px(fs * 1.4))
        else:
            row = min(fs * 2.2, (gy1 - gy0 + fs * 2) / len(strings))
            bx0, bx1 = sx0 + fs * 5.5, sx1 - fs * 3.6
            for i, k in enumerate(strings):
                y = gy0 - fs * 0.5 + row * (i + 0.5)
                val = 100.0 * per_ok[k] / per_n[k]
                col = GREEN if val >= 85 else YELLOW if val >= 60 else RED
                c.create_text(sx0, y, text=tr("Saite {n}", n=k + 1), anchor="w", fill=FG, font=font_px(fs))
                c.create_rectangle(bx0, y - row * 0.22, bx1, y + row * 0.22, fill=PANEL2, outline="")
                c.create_rectangle(bx0, y - row * 0.22, bx0 + (bx1 - bx0) * val / 100, y + row * 0.22, fill=col,
                                   outline="")
                c.create_text(sx1, y, text=f"{val:.0f} %", anchor="e", fill=col, font=font_px(fs, "bold"))
            c.create_text(sx0, gy1 + fs * 1.4, anchor="nw", fill=MUTED, font=font_px(fs * 0.8), width=sx1 - sx0,
                          text=tr("richtiger Ton und Timing mindestens „OK“"))

        # --- Tabelle ---
        ty = top_h + fs * 1.6
        c.create_text(pad, ty, text=tr("Deine Übungen"), anchor="nw", fill=FG, font=font_px(fs * 1.3, "bold"))
        c.create_text(w - pad, ty + fs * 0.4, text=tr("Ø = letzte 5 Durchgänge · Bestes Tempo = mit Note B oder besser · Zeile anklicken = filtern"),
                      anchor="ne", fill=MUTED, font=font_px(fs * 0.85))
        cols = [(tr("Übung"), 0.0), (tr("Durchgänge"), 0.37), (tr("Zuletzt"), 0.47), (tr("Bestes Tempo"), 0.56),
                (tr("Bestwert"), 0.67), (tr("Ø Noten"), 0.78), (tr("Ø Rhythmus"), 0.86), (tr("Timing"), 0.95)]
        hy = ty + fs * 2.4
        tw = w - 2 * pad
        for title, fx in cols:
            c.create_text(pad + tw * fx, hy, text=title, anchor="nw", fill=MUTED, font=font_px(fs, "bold"))
        row_h = fs * 1.9
        if not order:
            c.create_text(w / 2, hy + row_h * 2.5, fill=MUTED, font=font_px(fs * 1.1),
                          text=tr("Noch keine Daten. Spiele eine Übung bis zum Ende, dann erscheint sie hier."))
            return
        max_rows = max(0, int((h - pad - hy - row_h) // row_h))
        name_chars = max(10, int(tw * 0.36 / (fs * 0.55)))
        for i, g in enumerate(order[:max_rows]):
            d = groups[g]
            y = hy + row_h * (i + 1)
            tag = f"row{i}"
            sel = g == self.filter
            c.create_rectangle(pad - 8, y - fs * 0.35, w - pad + 8, y + row_h - fs * 0.35,
                               fill=PANEL2 if sel else PANEL, outline="", tags=(tag,))
            recent = d["runs"][-5:]
            name = self.group_names[g]
            if len(name) > name_chars:
                name = name[:name_chars - 1] + "…"
            if recent:
                np_ = sum(r["notes_pct"] for r in recent) / len(recent)
                rp = sum(r["rhythm_pct"] for r in recent) / len(recent)
                errs = [r["mean_err_ms"] for r in recent if r.get("mean_err_ms") is not None]
                me = sum(errs) / len(errs) if errs else None
            else:
                np_ = rp = me = None
            vals = [(name, FG), (str(len(d["runs"])), FG), (fmt_date(d["last"]), FG),
                    (f"{d['best_bpm']} BPM" if d["best_bpm"] else "–", FG),
                    (f"{fmt_int(d['best'][0])} · {d['best'][1]}" if d["best"] else "–", FG)]
            for v in (np_, rp):
                vals.append(("–", MUTED) if v is None else
                            (f"{v:.0f} %", GREEN if v >= 85 else YELLOW if v >= 60 else RED))
            if me is None:
                vals.append(("–", MUTED))
            else:
                vals.append((f"{me:+.0f} ms", GREEN if abs(me) < 15 else YELLOW if abs(me) < 35 else ORANGE))
            for ci, ((_t, fx), (v, col)) in enumerate(zip(cols, vals)):
                c.create_text(pad + tw * fx, y, text=v, anchor="nw", fill=col,
                              font=font_px(fs, "bold" if ci == 0 else "normal"), tags=(tag,))
            c.tag_bind(tag, "<Button-1>", lambda e, grp=g: self.toggle_filter(grp))
            c.tag_bind(tag, "<Enter>", lambda e: c.configure(cursor="hand2"))
            c.tag_bind(tag, "<Leave>", lambda e: c.configure(cursor=""))

    def toggle_filter(self, group):
        self.filter = None if self.filter == group else group
        self.redraw()

    # --- Notentrainer ----------------------------------------------------------------------------
    def redraw_notes(self):
        c = self.canvas
        c.delete("all")
        c.configure(cursor="")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 100 or h < 100:
            return
        s = self.app.settings
        hist = self.app.history
        pool = self.app.trainer.pool()
        focus_txt = tr({"off": "aus", "normal": "normal", "strong": "stark"}[s["focus"]])
        total = sum(hist.entry(m)["n"] for m in pool if hist.entry(m))
        self.info_lbl.configure(text=tr("{total} Versuche im aktuellen Tonumfang  ·  Schwere Noten bevorzugen: "
                                        "{focus} (änderbar unter Optionen)", total=total, focus=focus_txt))
        pad = 24
        fs = max(10, min(14, h * 0.022))

        # --- Balkendiagramm ---
        c.create_text(pad, pad, text=tr("Schwierigkeit je Note"), anchor="nw", fill=FG, font=font_px(fs * 1.3, "bold"))
        legend = [(GREEN, tr("leicht")), (YELLOW, tr("mittel")), (RED, tr("schwer")), (BORDER, tr("noch nicht geübt"))]
        lx = w - pad
        for col, txt in reversed(legend):
            t = c.create_text(lx, pad + fs * 0.7, text=txt, anchor="e", fill=MUTED, font=font_px(fs))
            bx0 = c.bbox(t)[0]
            c.create_rectangle(bx0 - fs - 6, pad + fs * 0.2, bx0 - 6, pad + fs * 1.2, fill=col, outline="")
            lx = bx0 - fs - 22

        ch_top, ch_bot = pad + fs * 3, h * 0.45
        n = len(pool)
        slot = (w - 2 * pad) / max(1, n)
        bw = max(2, slot * 0.7)
        for i, m in enumerate(pool):
            d = hist.difficulty(m)
            x = pad + slot * (i + 0.5)
            hh = (ch_bot - ch_top) * (0.06 if d is None else max(0.04, d))
            c.create_rectangle(x - bw / 2, ch_bot - hh, x + bw / 2, ch_bot, fill=difficulty_color(d), outline="")
            if m == self.app.trainer.target[0] if self.app.trainer.target else False:
                c.create_text(x, ch_bot - hh - 4, text="▼", anchor="s", fill=ACCENT, font=font_px(fs))
            label_every = 1 if slot >= fs * 2.4 else 2 if slot >= fs * 1.2 else 4
            if i % label_every == 0:
                c.create_text(x, ch_bot + 4, text=full_name(m, s["naming"]), anchor="n", fill=MUTED,
                              font=font_px(fs * (0.9 if slot >= fs * 2.4 else 0.8)))
        c.create_line(pad, ch_bot, w - pad, ch_bot, fill=BORDER)

        # --- Tabelle: schwierigste Noten ---
        ty = h * 0.45 + fs * 3.2
        c.create_text(pad, ty, text=tr("Deine schwierigsten Noten"), anchor="nw", fill=FG,
                      font=font_px(fs * 1.3, "bold"))
        weights = {m: hist.weight(m, s["focus"]) for m in pool}
        wsum = sum(weights.values()) or 1.0
        rows = [(hist.difficulty(m), m) for m in pool if hist.difficulty(m) is not None]
        rows.sort(reverse=True)
        cols = [(tr(t), fx) for t, fx in (("Note", 0.0), ("Versuche", 0.10), ("Richtig", 0.20), ("Übersprungen", 0.30),
                ("Fehlgriffe", 0.43), ("Ø Zeit", 0.54), ("Schwierigkeit", 0.64), ("Chance", 0.88))]
        hy = ty + fs * 2.4
        tw = w - 2 * pad
        for title, fx in cols:
            c.create_text(pad + tw * fx, hy, text=title, anchor="nw", fill=MUTED, font=font_px(fs, "bold"))
        row_h = fs * 1.9
        max_rows = max(0, int((h - pad - hy - row_h) // row_h))
        if not rows:
            c.create_text(w / 2, hy + row_h * 2.5, text=tr("Noch keine Daten. Übe im Notentrainer, dann siehst du "
                          "hier, welche Noten dir schwerfallen."), fill=MUTED, font=font_px(fs * 1.1))
            return
        for r, (d, m) in enumerate(rows[:max_rows]):
            y = hy + row_h * (r + 1)
            e = hist.entry(m)
            avg = f"{e['tsum'] / e['ok']:.1f} s" if e["ok"] else "–"
            vals = [full_name(m, s["naming"]), e["n"], e["ok"], e["skip"], e["wrong"], avg]
            for ci, ((_title, fx), v) in enumerate(zip(cols, vals)):
                c.create_text(pad + tw * fx, y, text=str(v), anchor="nw", fill=FG,
                              font=font_px(fs, "bold" if ci == 0 else "normal"))
            bx = pad + tw * 0.64
            bl = tw * 0.20
            c.create_rectangle(bx, y + fs * 0.25, bx + bl, y + fs * 1.05, fill=PANEL2, outline="")
            c.create_rectangle(bx, y + fs * 0.25, bx + bl * max(0.03, d), y + fs * 1.05,
                               fill=difficulty_color(d), outline="")
            c.create_text(pad + tw * 0.88, y, text=f"{100 * weights[m] / wsum:.1f} %", anchor="nw", fill=FG,
                          font=font_px(fs))


# ----------------------------------------------------------------------------------------------
# Fingerübungen: Metronom-Klick, Anschlag-Erkennung, Übungen und Bewertung
# ----------------------------------------------------------------------------------------------
SCORES_FILE = os.path.join(CONFIG_DIR, "exercise_scores.json")
COUNT_IN = 4  # Vorzähler

EX_KINDS = [
    ("chromatic", "Chromatisch 1-2-3-4 (hoch & runter)"),
    ("spider1324", "Spinne 1-3-2-4 (hoch & runter)"),
    ("spider1243", "Spinne 1-2-4-3 (hoch & runter)"),
    ("climb", "Chromatisch mit Lagenwechsel (+1 Bund pro Durchgang)"),
]
EX_PATTERNS = {"chromatic": [0, 1, 2, 3], "spider1324": [0, 2, 1, 3], "spider1243": [0, 1, 3, 2], "climb": [0, 1, 2, 3]}
NOTE_VALUES = [(1, "Viertel (1 pro Schlag)"), (2, "Achtel (2 pro Schlag)"), (3, "Triolen (3 pro Schlag)"),
               (4, "Sechzehntel (4 pro Schlag)")]

# (max. Abweichung in s, Bezeichnung, Anteil der Rhythmus-Punkte, Farbe)
TIMING_GRADES = [(0.025, "Perfekt", 1.0, GREEN), (0.050, "Gut", 0.75, "#9be15d"), (0.090, "OK", 0.4, YELLOW)]
GRADES = [(95, "S"), (88, "A"), (75, "B"), (60, "C"), (40, "D"), (0, "E")]


def build_exercise(kind, tuning, start_fret, reps):
    """Liste von (Saiten-Index, Bund); Saite 0 = tiefste Saite. Hoch über alle Saiten, dann zurück."""
    pat = EX_PATTERNS.get(kind, EX_PATTERNS["chromatic"])
    notes = []
    for r in range(max(1, reps)):
        base = start_fret + (r if kind == "climb" else 0)
        base = max(1, min(base, 21 - max(pat)))
        for s in range(len(tuning)):
            notes += [(s, base + f) for f in pat]
        for s in reversed(range(len(tuning))):
            notes += [(s, base + f) for f in reversed(pat)]
    return notes


def events_from_notes(notes, npb):
    """Gleichmäßiges Raster → Ereignisse (Position in Schlägen, Dauer in Schlägen, [(Saite, Bund, tot)])."""
    return [(i / npb, 1.0 / npb, [(s, f, False)]) for i, (s, f) in enumerate(notes)]


# ----------------------------------------------------------------------------------------------
# Guitar-Pro-Import (GP3/GP4/GP5) – eigene Muster für die Fingerübungen
# ----------------------------------------------------------------------------------------------
PATTERNS_FILE = os.path.join(CONFIG_DIR, "patterns.json")
GP_PREFIX = "gp:"


def gp_play_order(headers):
    """Taktreihenfolge mit ausgeschriebenen Wiederholungen (inkl. Klammern/Alternativen)."""
    order, i, rs, pass_no, jumps = [], 0, 0, 1, {}
    while i < len(headers) and len(order) < 4000:
        h = headers[i]
        if h.isRepeatOpen and rs != i:
            rs, pass_no = i, 1
        alt = h.repeatAlternative
        if alt and not (alt >> (pass_no - 1)) & 1:
            i += 1
            continue
        order.append(i)
        if h.repeatClose > 0:
            k = jumps.get(i, 0)
            if k < h.repeatClose:
                jumps[i] = k + 1
                pass_no += 1
                i = rs
                continue
            jumps[i] = 0
            pass_no = 1
        i += 1
    return order


def gp_is_drums(track):
    try:
        return bool(track.isPercussionTrack or track.channel.isPercussionChannel())
    except Exception:
        return bool(track.isPercussionTrack)


def gp_backing_track(track, headers, order, q):
    """Alle Noten einer Spur für die Band-Begleitung (Karaoke).
    notes: [[Position in Schlägen, Dauer in Schlägen, MIDI-Ton bzw. Drum-Key, Anschlagstärke 0–127], ...]"""
    import guitarpro
    nt = guitarpro.NoteType
    drums = gp_is_drums(track)
    offset = int(track.offset or 0)
    out, last, pos0 = [], {}, 0.0
    for mi in order:
        if mi >= len(track.measures):
            break
        m, h = track.measures[mi], headers[mi]
        for vi, voice in enumerate(m.voices):
            for b in voice.beats:
                if b.status != guitarpro.BeatStatus.normal:
                    continue
                pos = pos0 + (b.start - h.start) / q
                dur = b.duration.time / q
                for n in b.notes:
                    key = (vi, n.string)
                    if n.type == nt.tie:  # Haltebogen: vorherige Note verlängern
                        i = last.get(key)
                        if i is not None and not drums:
                            out[i][1] = max(out[i][1], pos + dur - out[i][0])
                        continue
                    if n.type == nt.rest:
                        continue
                    midi = int(n.value) if drums else int(n.realValue) + offset
                    vel = float(n.velocity or 95)
                    d = dur
                    eff = n.effect
                    if n.type == nt.dead:
                        d, vel = min(d, 0.1), vel * 0.6
                    if getattr(eff, "palmMute", False):
                        d, vel = min(d, 0.4), vel * 0.85
                    if getattr(eff, "staccato", False):
                        d *= 0.5
                    if getattr(eff, "ghostNote", False):
                        vel *= 0.6
                    last[key] = len(out)
                    out.append([pos, d, midi, vel])
        pos0 += h.length / q
    notes = [[round(p, 4), round(d, 4), m, int(round(v))] for p, d, m, v in out if 0 <= m < 128]
    return {"name": (track.name or "").strip(), "program": int(track.channel.instrument), "drums": drums,
            "vol": int(track.channel.volume), "notes": notes}


def parse_guitar_pro(path):
    """Liest eine GP3/4/5-Datei. Liefert pro Gitarrenspur mit Noten ein Muster (dict).
    Jedes Muster enthält unter "backing" die übrigen Spuren der Datei (für den Band-Modus)."""
    import guitarpro
    song = guitarpro.parse(path)
    headers = song.measureHeaders
    order = gp_play_order(headers)
    q = float(guitarpro.Duration.quarterTime)
    stem = os.path.splitext(os.path.basename(path))[0]
    title = (song.title or "").strip() or stem
    all_tracks = list(song.tracks)
    backing = {}
    for ti, track in enumerate(all_tracks):
        if track.isMute:
            continue
        try:
            bt = gp_backing_track(track, headers, order, q)
        except Exception:  # noqa: BLE001  (eine kaputte Spur soll den Import nicht verhindern)
            continue
        if bt["notes"]:
            backing[ti] = bt
    tracks = [t for t in all_tracks if not gp_is_drums(t) and t.strings]
    result = []
    for track in tracks:
        own = all_tracks.index(track)
        strings = sorted(track.strings, key=lambda g: g.number)  # Saite 1 = höchste
        nstr = len(strings)
        tuning = [g.value + int(track.offset or 0) for g in reversed(strings)]  # tief → hoch (+ Kapodaster)
        events, bars, pos0, length = {}, [], 0.0, 0.0
        for mi in order:
            if mi >= len(track.measures):
                break
            m, h = track.measures[mi], headers[mi]
            bars.append(pos0)
            has_notes = False
            for voice in m.voices:
                for b in voice.beats:
                    if b.status != guitarpro.BeatStatus.normal:
                        continue
                    notes = []
                    for n in b.notes:
                        if n.type in (guitarpro.NoteType.tie, guitarpro.NoteType.rest):
                            continue
                        si = nstr - n.string
                        if 0 <= si < nstr:
                            notes.append([si, int(n.value), n.type == guitarpro.NoteType.dead])
                    if not notes:
                        continue
                    has_notes = True
                    pos = round(pos0 + (b.start - h.start) / q, 4)
                    dur = b.duration.time / q
                    ev = events.setdefault(pos, [pos, dur, []])
                    ev[1] = min(ev[1], dur)
                    for nt in notes:
                        if all(x[0] != nt[0] for x in ev[2]):
                            ev[2].append(nt)
            pos0 += h.length / q
            if has_notes:
                length = pos0
        if not events:
            continue
        name = title if len(tracks) == 1 else f"{title} – {track.name}"
        result.append({
            "id": f"{stem}|{track.name}", "name": name, "file": os.path.basename(path), "track": track.name,
            "tuning": tuning, "bpm": int(song.tempo), "length": length,
            "bars": [b for b in bars if b < length - 1e-6],
            "events": [events[k] for k in sorted(events)],
            "backing": [bt for ti, bt in backing.items() if ti != own],
        })
    return result


def pattern_events(p, reps):
    """Muster × Durchgänge → (Ereignisse, Länge in Schlägen, Taktanfänge)."""
    events, bars = [], []
    L = float(p["length"])
    for r in range(max(1, reps)):
        events += [(pos + r * L, dur, [tuple(n) for n in notes]) for pos, dur, notes in p["events"]]
        bars += [b + r * L for b in p["bars"]]
    return events, L * max(1, reps), bars


def load_patterns():
    try:
        with open(PATTERNS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [p for p in data if isinstance(p, dict) and p.get("events")]
    except Exception:
        return []


def save_patterns(patterns):
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        tmp = PATTERNS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(patterns, f, ensure_ascii=False)
        os.replace(tmp, PATTERNS_FILE)
    except Exception:
        pass


def tuning_text(tuning, naming="international"):
    return " ".join(note_name(m, naming) for m in tuning)


def list_output_devices(api_name=None):
    apis = sd.query_hostapis()
    return [(i, d["name"]) for i, d in enumerate(sd.query_devices())
            if d["max_output_channels"] > 0 and (api_name is None or apis[d["hostapi"]]["name"] == api_name)]


def output_device_candidates(settings):
    """Klick-Ausgabe in Reihenfolge: gewähltes Gerät → Standard der Eingangs-API → System-Standard → MME."""
    apis = sd.query_hostapis()
    api_name = settings.get("hostapi")
    cands = []
    if settings.get("out_device"):
        cands += [i for i, n in list_output_devices(api_name) if n == settings["out_device"]]
    for wanted in (api_name, None, "MME"):
        if wanted is None:
            try:
                d = sd.default.device[1]
                if d is not None and d >= 0:
                    cands.append(int(d))
            except Exception:
                pass
            continue
        for a in apis:
            if a["name"] == wanted and a.get("default_output_device", -1) >= 0:
                cands.append(a["default_output_device"])
    return list(dict.fromkeys(cands))


def make_click(sr, freq, gain):
    """Kurzer, schnell abklingender Klick (klingt nach ~20 ms ab, damit er nicht als Gitarrenton gilt)."""
    n = int(sr * 0.03)
    t = np.arange(n) / sr
    tone = (0.7 * np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * freq * 2.01 * t)) * np.exp(-t / 0.004)
    noise = np.random.default_rng(7).standard_normal(n) * 0.25 * np.exp(-t / 0.0012)
    return ((tone + noise) * gain).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# Band-Modus (Karaoke): die übrigen Spuren einer Guitar-Pro-Datei werden synthetisiert
# ----------------------------------------------------------------------------------------------
def gm_voice(program):
    """General-MIDI-Programm → Klangtyp des eingebauten Synthesizers."""
    p = int(program)
    if p < 8:
        return "piano"
    if p < 16 or p == 47 or 112 <= p < 120:
        return "bell"
    if p < 24:
        return "organ"
    if p in (29, 30):
        return "dist"
    if p < 32 or p in (45, 46) or 104 <= p < 112:
        return "pluck"
    if p < 40:
        return "bass"
    if p < 56 or 88 <= p < 96:
        return "pad"
    if p < 64:
        return "brass"
    if p < 80:
        return "reed"
    return "lead"


# Klangtypen: Obertöne hell/dunkel (Funktion von k), Einschwingzeit, Abklingzeit T60 (None = gehalten),
# Ausklingzeit, Helligkeitsverlauf (tau > 0: hell → dunkel, < 0: dunkel → hell, None: Mischung 0.5)
SYNTH_VOICES = {
    "pluck": dict(bright=lambda k: k ** -1.1, dark=lambda k: k ** -3.0, att=0.002, t60=2.2, rel=0.04, tau=0.15, gain=0.8),
    "bass": dict(bright=lambda k: k ** -1.4, dark=lambda k: k ** -3.5, att=0.003, t60=3.0, rel=0.05, tau=0.12, gain=1.0),
    "piano": dict(bright=lambda k: k ** -1.3, dark=lambda k: k ** -3.0, att=0.002, t60=2.6, rel=0.08, tau=0.35, gain=0.8),
    "bell": dict(bright=lambda k: 1.0 if k in (1, 3, 6) else 0.0, dark=lambda k: 1.0 if k == 1 else 0.0,
                 att=0.002, t60=1.6, rel=0.1, tau=0.3, gain=0.5),
    "organ": dict(bright=lambda k: {1: 1.0, 2: 0.7, 3: 0.5, 4: 0.35, 6: 0.25, 8: 0.2}.get(k, 0.0),
                  dark=lambda k: {1: 1.0, 2: 0.7, 3: 0.5, 4: 0.35, 6: 0.25, 8: 0.2}.get(k, 0.0),
                  att=0.01, t60=None, rel=0.06, tau=None, gain=0.45),
    "dist": dict(bright=lambda k: 1.0 / k, dark=lambda k: k ** -2.0, att=0.004, t60=4.0, rel=0.05, tau=0.4, gain=0.45),
    "pad": dict(bright=lambda k: 1.0 / k, dark=lambda k: k ** -2.2, att=0.12, t60=None, rel=0.25, tau=None, gain=0.4),
    "brass": dict(bright=lambda k: 1.0 / k, dark=lambda k: k ** -2.5, att=0.035, t60=None, rel=0.08, tau=-0.06, gain=0.45),
    "reed": dict(bright=lambda k: 1.0 / k if k % 2 else 0.1 / k, dark=lambda k: k ** -2.5 if k % 2 else 0.0,
                 att=0.03, t60=None, rel=0.06, tau=None, gain=0.45),
    "lead": dict(bright=lambda k: 1.0 / k, dark=lambda k: k ** -1.8, att=0.008, t60=None, rel=0.05, tau=None, gain=0.4),
}
_WT_N = 2048
_WT_PHASE = np.arange(_WT_N) * (2.0 * np.pi / _WT_N)


def _wavetable(fn, nh):
    w = np.zeros(_WT_N)
    for k in range(1, nh + 1):
        a = fn(k)
        if a:
            w += a * np.sin(k * _WT_PHASE)
    return (w / max(1e-9, float(np.abs(w).max()))).astype(np.float32)


def synth_note(voice, freq, dur_s, sr):
    """Ein Ton eines Begleitinstruments (Wavetable + Hüllkurve), Länge = Notenlänge + Ausklingen."""
    v = SYNTH_VOICES[voice]
    nh = max(1, min(32, int(sr * 0.45 / freq)))
    t60 = v["t60"]
    if t60 is not None:
        t60 = t60 * (1.6 - 0.9 * clamp01((freq - 80.0) / 900.0))  # tiefe Töne klingen länger
    length = min(dur_s + v["rel"], 6.0)
    n = max(16, int(length * sr))
    t = np.arange(n, dtype=np.float64) / sr
    idx = (np.arange(n, dtype=np.float64) * (freq * _WT_N / sr) % _WT_N).astype(np.int32)
    tb, td = _wavetable(v["bright"], nh), _wavetable(v["dark"], nh)
    if v["tau"] is None:
        wave = (0.5 * (tb + td))[idx]
    else:
        m = np.exp(-t / abs(v["tau"]))
        if v["tau"] < 0:
            m = 1.0 - m
        wave = td[idx] + m * (tb[idx] - td[idx])
    if voice == "dist":
        wave = np.tanh(3.0 * wave) / np.tanh(3.0)
    env = np.clip(t / v["att"], 0.0, 1.0) * np.clip(1.0 - (t - dur_s) / v["rel"], 0.0, 1.0)
    if t60 is not None:
        env *= np.exp(-6.9 * t / t60)
    return (wave * env * v["gain"]).astype(np.float32)


def synth_drum(key, sr):
    """Einfache Drum-Sounds für die General-MIDI-Schlagzeugbelegung."""
    rng = np.random.default_rng(1000 + key)

    def T(sec):
        return np.arange(int(sec * sr)) / sr

    def hp_noise(n):  # hochpassgefiltertes Rauschen
        return np.diff(rng.standard_normal(n + 2), 2) / 2.5

    toms = {41: 70, 43: 82, 45: 98, 47: 115, 48: 135, 50: 160}
    if key in (35, 36):  # Bassdrum
        t = T(0.45)
        f = 48 + 100 * np.exp(-t / 0.035)
        x = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.16) + 0.4 * hp_noise(len(t)) * np.exp(-t / 0.003)
        g = 1.0
    elif key in (38, 40):  # Snare
        t = T(0.3)
        x = (0.9 * hp_noise(len(t)) * np.exp(-t / 0.075)
             + 0.6 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.045))
        g = 0.75
    elif key == 39:  # Klatschen
        t = T(0.25)
        env = np.exp(-t / 0.06) * (1 + 0.6 * (np.sin(2 * np.pi * 90 * t) > 0) * (t < 0.03))
        x, g = hp_noise(len(t)) * env, 0.5
    elif key == 37:  # Sidestick
        t = T(0.06)
        x = (np.sin(2 * np.pi * 1700 * t) + hp_noise(len(t))) * np.exp(-t / 0.012)
        g = 0.4
    elif key in (42, 44):  # Hi-Hat geschlossen / Pedal
        t = T(0.09)
        x, g = hp_noise(len(t)) * np.exp(-t / 0.018), 0.3
    elif key == 46:  # Hi-Hat offen
        t = T(0.5)
        x, g = hp_noise(len(t)) * np.exp(-t / 0.13), 0.28
    elif key in toms:
        t = T(0.5)
        f0 = toms[key]
        f = f0 * (1 + 0.5 * np.exp(-t / 0.05))
        x = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / 0.22) + 0.2 * hp_noise(len(t)) * np.exp(-t / 0.01)
        g = 0.8
    elif key in (49, 52, 55, 57):  # Crash / China / Splash
        t = T(1.8)
        metal = sum(np.sin(2 * np.pi * f * t + i) for i, f in enumerate((3570, 4720, 5850, 7130))) * 0.15
        x, g = (hp_noise(len(t)) + metal) * np.exp(-t / 0.5), 0.4
    elif key in (51, 53, 59):  # Ride
        t = T(1.2)
        metal = sum(np.sin(2 * np.pi * f * t + i) for i, f in enumerate((3150, 4280, 5240, 6390)))
        bell = 1.5 if key == 53 else 0.3
        x = (0.35 * hp_noise(len(t)) * np.exp(-t / 0.08) + 0.25 * metal * np.exp(-t / 0.4)
             + bell * np.sin(2 * np.pi * 2600 * t) * np.exp(-t / 0.3))
        g = 0.25
    elif key == 56:  # Kuhglocke
        t = T(0.3)
        x = (np.sign(np.sin(2 * np.pi * 545 * t)) + np.sign(np.sin(2 * np.pi * 815 * t))) * np.exp(-t / 0.07)
        g = 0.25
    else:  # Tamburin, Shaker & Co.
        t = T(0.15)
        x, g = hp_noise(len(t)) * np.exp(-t / 0.04), 0.25
    x = x / max(1e-9, float(np.abs(x).max()))
    fade = np.clip((len(x) - np.arange(len(x))) / (0.01 * sr), 0.0, 1.0)
    return (x * fade * g).astype(np.float32)


# --- Original-Instrumente: Sampler für die General-MIDI-Klangbank von Windows (gm.dls, Roland GS) ---------
GM_DLS_PATH = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "System32", "drivers", "gm.dls")


def _riff_chunks(d, off, end):
    """(ID, LIST-Typ oder None, Datenanfang, Datenende) aller Chunks zwischen off und end."""
    while off + 8 <= end:
        cid = bytes(d[off:off + 4])
        sz = struct.unpack_from("<I", d, off + 4)[0]
        if cid in (b"LIST", b"RIFF"):
            yield cid, bytes(d[off + 8:off + 12]), off + 12, off + 8 + sz
        else:
            yield cid, None, off + 8, off + 8 + sz
        off += 8 + sz + (sz & 1)


def _time_cents(v):
    return 0.0 if v == -0x80000000 else 2.0 ** (v / 65536.0 / 1200.0)


class DlsBank:
    """Minimaler DLS-Level-1-Sampler: Instrumente mit Tastenbereichen, Samples mit Schleifen,
    Lautstärke-Hüllkurve (EG1). Reicht für die GM-Klangbank von Windows."""

    def __init__(self, path):
        with open(path, "rb") as f:
            d = memoryview(f.read())
        if bytes(d[0:4]) != b"RIFF" or bytes(d[8:12]) != b"DLS ":
            raise ValueError("keine DLS-Datei")
        self.d = d
        self.instruments = {}  # (Drums?, Programm) → {"regions": [...], "art": {...}}
        self.cues = []
        self.waves = {}
        wvpl = None
        for cid, typ, a, b in _riff_chunks(d, 12, len(d)):
            if typ == b"lins":
                for _c, t2, a2, b2 in _riff_chunks(d, a, b):
                    if t2 == b"ins ":
                        self._parse_ins(a2, b2)
            elif cid == b"ptbl":
                cb, n = struct.unpack_from("<II", d, a)
                self.cues = list(struct.unpack_from(f"<{n}I", d, a + cb))
            elif typ == b"wvpl":
                wvpl = a
        if wvpl is None or not self.cues or not self.instruments:
            raise ValueError("DLS-Datei unvollständig")
        self.wvpl = wvpl

    # --- Einlesen ------------------------------------------------------------------------------
    def _parse_ins(self, a, b):
        d = self.d
        key, regions, art = None, [], None
        for cid, typ, a2, b2 in _riff_chunks(d, a, b):
            if cid == b"insh":
                _n, bank, prog = struct.unpack_from("<III", d, a2)
                if (bank >> 8) & 0x7F or bank & 0x7F:  # nur die GM-Grundbank (keine GS-Varianten)
                    return
                key = (bool(bank & 0x80000000), prog & 0x7F)
            elif typ == b"lrgn":
                for _c, t3, a3, b3 in _riff_chunks(d, a2, b2):
                    if t3 == b"rgn ":
                        r = self._parse_rgn(a3, b3)
                        if r is not None:
                            regions.append(r)
            elif typ == b"lart":
                art = self._parse_lart(a2, b2)
        if key is not None and regions and key not in self.instruments:
            self.instruments[key] = {"regions": regions, "art": art or self._parse_art([])}

    def _parse_rgn(self, a, b):
        d = self.d
        r = {"wsmp": None, "art": None, "wave": None}
        for cid, typ, a2, b2 in _riff_chunks(d, a, b):
            if cid == b"rgnh":
                r["klo"], r["khi"], r["vlo"], r["vhi"], _opt, r["group"] = struct.unpack_from("<HHHHHH", d, a2)
            elif cid == b"wsmp":
                r["wsmp"] = self._parse_wsmp(a2)
            elif cid == b"wlnk":
                r["wave"] = struct.unpack_from("<HHII", d, a2)[3]
            elif typ == b"lart":
                r["art"] = self._parse_lart(a2, b2)
        return r if r["wave"] is not None and "klo" in r else None

    def _parse_wsmp(self, a):
        cb, unity, fine, atten, _opt, nloops = struct.unpack_from("<IHhiII", self.d, a)
        loop = None
        if nloops:
            _cb, _typ, start, length = struct.unpack_from("<IIII", self.d, a + cb)
            if length > 1:
                loop = (start, length)
        return {"unity": unity, "fine": fine, "gain": 10.0 ** (atten / 655360.0 / 20.0), "loop": loop}

    def _parse_lart(self, a, b):
        blocks = []
        for cid, _t, a2, _b2 in _riff_chunks(self.d, a, b):
            if cid == b"art1":
                cb, n = struct.unpack_from("<II", self.d, a2)
                for i in range(n):
                    blocks.append(struct.unpack_from("<HHHHi", self.d, a2 + cb + 12 * i))
        return self._parse_art(blocks)

    @staticmethod
    def _parse_art(blocks):
        art = {"attack": 0.0, "decay": 0.0, "sustain": 1.0, "release": 0.03, "decay_key": 0.0}
        for src, _ctl, dst, _tr, scale in blocks:
            if src == 0:  # konstante Werte
                if dst == 0x0206:
                    art["attack"] = _time_cents(scale)
                elif dst == 0x0207:
                    art["decay"] = _time_cents(scale)
                elif dst == 0x0209:
                    art["release"] = _time_cents(scale)
                elif dst == 0x020A:
                    art["sustain"] = min(1.0, max(0.0, scale / 65536.0 / 1000.0))
            elif src == 3 and dst == 0x0207:  # Tastennummer → Abklingzeit
                art["decay_key"] = scale / 65536.0
        return art

    def wave(self, idx):
        """Sample idx aus dem Wave-Pool → (float32-Daten, Abtastrate, wsmp)."""
        if idx in self.waves:
            return self.waves[idx]
        d = self.d
        off = self.wvpl + self.cues[idx]
        sz = struct.unpack_from("<I", d, off + 4)[0]
        fmt, data, ws = None, None, None
        for cid, _t, a, b in _riff_chunks(d, off + 12, off + 8 + sz):
            if cid == b"fmt ":
                fmt = struct.unpack_from("<HHIIHH", d, a)
            elif cid == b"data":
                data = (a, b)
            elif cid == b"wsmp":
                ws = self._parse_wsmp(a)
        if fmt is None or data is None:
            raise ValueError("Sample ohne Daten")
        tag, ch, rate, _bps, _align, bits = fmt
        raw = bytes(d[data[0]:data[1]])
        if bits == 8:
            x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            x = np.frombuffer(raw[:len(raw) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        if ch > 1:
            x = x[::ch]
        self.waves[idx] = (x, rate, ws)
        return self.waves[idx]

    # --- Abspielen -----------------------------------------------------------------------------
    def instrument(self, program, drums):
        if drums:
            return self.instruments.get((True, int(program))) or self.instruments.get((True, 0))
        return self.instruments.get((False, int(program) & 0x7F))

    @staticmethod
    def region(inst, key, vel=100):
        regs = inst["regions"]
        cand = [r for r in regs if r["klo"] <= key <= r["khi"]] or \
            [min(regs, key=lambda r: min(abs(key - r["klo"]), abs(key - r["khi"])))]
        return next((r for r in cand if r["vlo"] <= vel <= r["vhi"]), cand[0])

    def render_note(self, inst, key, vel, dur_s, sr, cents=0.0, release=None):
        """Ein Ton (Tastennummer key, Anschlag vel) mit Notenlänge dur_s, inkl. Ausklingen
        (cents: Verstimmung, z. B. für einen anderen Kammerton; release: feste Ausklingzeit)."""
        reg = self.region(inst, key, vel)
        x, rate, ws_wave = self.wave(reg["wave"])
        ws = reg["wsmp"] or ws_wave or {"unity": 60, "fine": 0, "gain": 1.0, "loop": None}
        art = reg["art"] or inst["art"]
        ratio = 2.0 ** ((key - ws["unity"]) / 12.0 + (ws["fine"] + cents) / 1200.0) * rate / sr
        rel = min(art["release"], 1.5) if release is None else release
        n = int((dur_s + rel) * sr)
        pos = np.arange(n, dtype=np.float64) * ratio
        loop = ws["loop"]
        if loop and loop[0] + loop[1] <= len(x):
            ls, ll = loop
            m = pos >= ls + ll
            pos[m] = ls + np.mod(pos[m] - ls, ll)
        else:
            n = min(n, max(0, int((len(x) - 1) / ratio)))
            pos = pos[:n]
        if n <= 0:
            return np.zeros(1, dtype=np.float32)
        y = np.interp(pos, np.arange(len(x)), x)
        # Lautstärke-Hüllkurve: Anstieg linear, Abklingen/Ausklingen linear in dB (wie bei DLS)
        t = np.arange(n) / sr
        att = max(art["attack"], 0.001)
        dec = art["decay"] * 2.0 ** (art["decay_key"] * key / 128.0 / 1200.0)
        sus_db = -96.0 * (1.0 - art["sustain"])
        if dec > 0:
            lvl_db = np.maximum(-96.0 * np.clip(t - att, 0, None) / dec, sus_db)
        else:
            lvl_db = np.full(n, sus_db)
        off_db = float(lvl_db[min(n - 1, int(dur_s * sr))])
        if rel > 0:
            rel_db = off_db - 96.0 * np.clip(t - dur_s, 0, None) / max(rel, 1e-3)
            lvl_db = np.where(t > dur_s, rel_db, lvl_db)
        env = np.clip(t / att, 0.0, 1.0) * 10.0 ** (lvl_db / 20.0)
        env[-min(n, 64):] *= np.linspace(1.0, 0.0, min(n, 64))
        return (y * env * ws["gain"] * (max(1.0, vel) / 127.0) ** 2).astype(np.float32)


_GM_BANK = None


def gm_bank():
    """Die Windows-GM-Klangbank (einmal geladen); None, wenn sie fehlt."""
    global _GM_BANK
    if _GM_BANK is None:
        try:
            _GM_BANK = DlsBank(GM_DLS_PATH)
        except Exception:  # noqa: BLE001
            _GM_BANK = False
    return _GM_BANK or None


def render_backing(tracks, bpm, length, sr, a4=440.0, bank="auto"):
    """Ein Durchgang der Begleitung als Mono-Signal (Zeit 0 = erster Schlag des Musters).
    Das Signal ist länger als das Muster: Töne klingen in den nächsten Durchgang hinein."""
    beat = 60.0 / bpm
    out = np.zeros(int((length * beat + 6.5) * sr), dtype=np.float32)
    cache = {}
    if bank == "auto":
        bank = gm_bank()
    cents = 1200.0 * math.log2(a4 / 440.0)
    for track in tracks:
        drums = track.get("drums")
        program = int(track.get("program", 0))
        voice = None if drums else gm_voice(program)
        inst = bank.instrument(program, drums) if bank else None
        tgain = (max(0, min(127, int(track.get("vol", 100)))) / 127.0) ** 1.6
        choke = {}
        if inst is not None and drums:
            # Exklusivgruppen (z. B. Hi-Hat): ein neuer Schlag der Gruppe beendet den vorherigen
            nxt = {}
            for i, (pos, _d, midi, _v) in sorted(enumerate(track["notes"]), key=lambda e: -e[1][0]):
                g = bank.region(inst, int(midi))["group"]
                if g:
                    if g in nxt and nxt[g] > pos + 1e-6:
                        choke[i] = (nxt[g] - pos) * beat
                    nxt[g] = pos
        for i, (pos, dur, midi, vel) in enumerate(track["notes"]):
            if pos >= length - 1e-6:
                continue
            if inst is not None:  # Original-Instrument aus der GM-Klangbank
                vq = int(min(127, max(8, round(vel / 8.0) * 8)))
                if drums:  # Schlagzeug klingt unabhängig von der Notenlänge aus (außer Choke)
                    dq, rel = (round(min(2.0, choke[i]), 2), 0.02) if i in choke else (2.0, None)
                else:
                    dq, rel = round(max(0.02, dur * beat), 2), None
                key = ("gm", program, drums, midi, vq, dq, rel)
                if key not in cache:
                    cache[key] = bank.render_note(inst, int(midi), vq, dq, sr, 0.0 if drums else cents, rel) * 1.6
                w = cache[key]
                s = int(round(pos * beat * sr))
                e = min(len(out), s + len(w))
                if e > s:
                    out[s:e] += w[:e - s] * tgain
                continue
            if drums:
                key = ("d", midi)
                if key not in cache:
                    cache[key] = synth_drum(int(midi), sr)
            else:
                dq = round(max(0.02, dur * beat), 2)
                key = (voice, midi, dq)
                if key not in cache:
                    cache[key] = synth_note(voice, midi_to_freq(midi, a4), dq, sr)
            w = cache[key]
            s = int(round(pos * beat * sr))
            e = min(len(out), s + len(w))
            if e > s:
                out[s:e] += w[:e - s] * (tgain * (max(1.0, vel) / 127.0) ** 1.3)
    peak = float(np.abs(out).max()) if len(out) else 0.0
    if peak > 1e-6:
        out *= min(4.0, 0.8 / peak)
    return out


def backing_signal(one_pass, length, reps, bpm, sr):
    """Einen gerenderten Durchgang für mehrere Durchgänge aneinanderreihen (Ausklingen überlappt)."""
    step = length * 60.0 / bpm * sr
    reps = max(1, reps)
    out = np.zeros(int(round(step * (reps - 1))) + len(one_pass), dtype=np.float32)
    for r in range(reps):
        s = int(round(step * r))
        out[s:s + len(one_pass)] += one_pass
    return out


class Metronome:
    """Eigener Ausgabe-Stream. Klicks werden sample-genau zu Zeitpunkten der PortAudio-Uhr ausgegeben
    (dieselbe Uhr, mit der auch die Eingangs-Samples gestempelt werden)."""

    def __init__(self):
        self.stream = None
        self.sr = 48000
        self.pos = 0
        self.ref = None  # (Sample-Position, DAC-Zeit) des ersten Blocks
        self.schedule = None  # (t0, Schlagdauer, Anzahl Schläge, Betonung alle n)
        self.volume = 0.6
        self.count_vol = 0.0  # Mindestlautstärke der Vorzähler-Klicks (Band-Modus ohne Klick)
        self.backing = None  # (Signal, Startzeit in der PortAudio-Uhr)
        self.backing_vol = 0.0
        self.clicks = None
        self.error = None

    @property
    def active(self):
        return self.stream is not None and self.stream.active

    def open(self, candidates):
        self.close()
        self.error = None
        for dev in candidates:
            try:
                info = sd.query_devices(dev)
            except Exception as e:  # noqa: BLE001
                self.error = e
                continue
            nch = max(1, min(2, int(info["max_output_channels"])))
            for sr in dict.fromkeys((int(info["default_samplerate"]) or 48000, 48000, 44100)):
                try:
                    self.sr, self.pos, self.ref, self.schedule = sr, 0, None, None
                    self.clicks = (make_click(sr, 1700, 1.0), make_click(sr, 1100, 0.7))
                    st = sd.OutputStream(device=dev, channels=nch, samplerate=sr, dtype="float32",
                                         callback=self._callback, latency="low")
                    st.start()
                    self.stream = st
                    return True
                except Exception as e:  # noqa: BLE001
                    self.error = e
        return False

    def close(self):
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
        self.stream = None
        self.schedule = None
        self.backing = None

    def time(self):
        return self.stream.time

    def _callback(self, outdata, frames, time_info, status):
        outdata.fill(0.0)
        if self.ref is None:
            dac = time_info.outputBufferDacTime or (time_info.currentTime + 0.02)
            self.ref = (self.pos, dac)
        sch = self.schedule
        p0, d0 = self.ref
        sr = self.sr
        b0, b1 = self.pos, self.pos + frames
        if sch is not None and (self.volume > 0 or self.count_vol > 0):
            t0, beat, n, accents = sch
            clen = len(self.clicks[0])
            kmin = max(0, int(math.floor(((b0 - clen - p0) / sr + d0 - t0) / beat)))
            kmax = min(n - 1, int(math.ceil(((b1 - p0) / sr + d0 - t0) / beat)))
            for k in range(kmin, kmax + 1):
                vol = max(self.volume, self.count_vol) if k < COUNT_IN else self.volume
                if vol <= 0:
                    continue
                s = p0 + int(round((t0 + k * beat - d0) * sr))
                click = self.clicks[0 if accents[k] else 1]
                a, b = max(b0, s), min(b1, s + clen)
                if b > a:
                    outdata[a - b0:b - b0, :] += (click[a - s:b - s] * vol)[:, None]
        bk = self.backing
        if bk is not None and self.backing_vol > 0:
            sig, tb = bk
            s = p0 + int(round((tb - d0) * sr))
            a, b = max(b0, s), min(b1, s + len(sig))
            if b > a:
                outdata[a - b0:b - b0, :] += (sig[a - s:b - s] * self.backing_vol)[:, None]
            np.clip(outdata, -1.0, 1.0, out=outdata)
        self.pos += frames


class PlayAnalyzer:
    """Zerlegt das Eingangssignal in bestätigte Anschläge (Onsets) und Tonhöhen-Frames,
    jeweils mit Zeitstempel in der PortAudio-Uhr."""

    SPEC_WIN_S = 0.1  # Fensterlänge für die Akkord-Analyse (Frequenzauflösung ~10 Hz)

    def __init__(self, sr, fmin, gate_db, a4, spectra=False):
        self.sr = sr
        self.fmin = fmin
        self.gate = gate_db
        self.a4 = a4
        self.hop = max(64, int(round(sr * 0.008)))
        self.win = int(min(sr * 0.12, max(1024, 2.3 * sr / fmin)))
        # Akkorde: Spektralspitzen je Hop (nur wenn die Übung Akkorde enthält)
        self.spectra = spectra
        self.swin = int(sr * self.SPEC_WIN_S) if spectra else 0
        if spectra:
            self.nfft = 1 << int(math.ceil(math.log2(self.swin * 3)))
            self.hann = np.hanning(self.swin)
            self.bin_lo = max(2, int(30.0 * self.nfft / sr))
            self.bin_hi = min(self.nfft // 2 - 2, int(1500.0 * self.nfft / sr))
        self.specs = []  # (t_start, t_end, (Frequenzen, Beträge) oder None)
        self.spec_starts = []
        self.t_ref = None
        self.buf = np.zeros(0, dtype=np.float32)
        self.buf_start = 0
        self.total = 0
        self.next_hop = 0
        self.prev = 0.0
        self.prev_d = np.zeros(self.hop, dtype=np.float32)
        self.rms = []
        self.hf = []
        self.pending = []  # unbestätigte Onsets (Sample, Hop-Index)
        self.onsets = []  # bestätigte Onset-Zeiten
        self.frames = []  # (t_start, t_end, midi oder None)
        self.frame_starts = []
        self.last_cand = -10 ** 9

    @property
    def win_s(self):
        return self.win / self.sr

    def t(self, sample):
        return self.t_ref + sample / self.sr

    def time_done(self):
        return None if self.t_ref is None else self.t(self.next_hop)

    def feed(self, x, adc_time):
        if self.t_ref is None:
            self.t_ref = adc_time
        self.buf = np.concatenate((self.buf, np.asarray(x, dtype=np.float32)))
        self.total += len(x)
        while self.next_hop + self.hop <= self.total:
            self._process_hop()
        keep = self.next_hop - max(self.win, self.swin) - 2 * self.hop
        if keep > self.buf_start:
            self.buf = self.buf[keep - self.buf_start:]
            self.buf_start = keep

    def _seg(self, a, b):
        return self.buf[max(a, self.buf_start) - self.buf_start: b - self.buf_start]

    def _process_hop(self):
        h0 = self.next_hop
        h1 = h0 + self.hop
        x = self._seg(h0, h1).astype(np.float64)
        d = np.diff(np.concatenate(([self.prev], x)))
        self.prev = x[-1]
        k = len(self.rms)
        rms_db = 10.0 * math.log10(float(np.mean(x * x)) + 1e-12)
        hf_db = 10.0 * math.log10(float(np.mean(d * d)) + 1e-12)
        self.rms.append(rms_db)
        self.hf.append(hf_db)

        # Anschlag: deutlicher Anstieg der Höhenenergie (Pick-Attack) über der Rauschschwelle
        if k >= 3 and rms_db >= self.gate:
            rise = hf_db - min(self.hf[k - 1], self.hf[k - 2])
            if rise >= 8.0 and h0 - self.last_cand > 0.05 * self.sr:
                both = np.abs(np.concatenate((self.prev_d, d)))
                peak = float(both.max())
                first = int(np.argmax(both > 0.3 * peak)) if peak > 0 else len(self.prev_d)
                onset = h0 - len(self.prev_d) + first
                self.last_cand = onset
                self.pending.append(onset)
        self.prev_d = d.astype(np.float32)

        # Bestätigung: ein Gitarrenton klingt nach 35 ms noch, ein Klick (Übersprechen) nicht
        still = []
        for onset in self.pending:
            idx_after = (onset + int(0.035 * self.sr)) // self.hop
            if idx_after >= len(self.rms):
                still.append(onset)
                continue
            i0 = onset // self.hop
            peak = max(self.rms[i0:i0 + 3])
            after = self.rms[idx_after]
            if after >= self.gate and after >= peak - 15.0:
                self.onsets.append(self.t(onset))
        self.pending = still

        # Tonhöhe auf dem Fenster, das mit diesem Hop endet
        wa = h1 - self.win
        if wa >= self.buf_start and wa >= 0:
            w = self._seg(wa, h1)
            midi = None
            if 10.0 * math.log10(float(np.mean(w.astype(np.float64) ** 2)) + 1e-12) >= self.gate:
                f, _conf = detect_pitch(w, self.sr, fmin=self.fmin, fmax=FREQ_MAX)
                if f is not None:
                    midi = freq_to_midi(f, self.a4)
            ts = self.t(wa)
            self.frames.append((ts, self.t(h1), midi))
            self.frame_starts.append(ts)
        if self.spectra:
            sa = h1 - self.swin
            if sa >= self.buf_start and sa >= 0:
                w = self._seg(sa, h1).astype(np.float64)
                pk = None
                if 10.0 * math.log10(float(np.mean(w * w)) + 1e-12) >= self.gate:
                    pk = self._peaks(w)
                ts = self.t(sa)
                self.specs.append((ts, self.t(h1), pk))
                self.spec_starts.append(ts)
        self.next_hop = h1

    def _peaks(self, w):
        """Deutliche Spektralspitzen zwischen 30 und 1500 Hz: (Frequenzen, Beträge)."""
        X = np.abs(np.fft.rfft(w * self.hann, self.nfft))
        lo, hi = self.bin_lo, self.bin_hi
        seg = X[lo - 1:hi + 2]
        mx = float(seg.max())
        if mx <= 0:
            return None
        c = seg[1:-1]
        idx = np.nonzero((c > seg[:-2]) & (c >= seg[2:]) & (c >= mx * 10 ** (-35 / 20)))[0]
        if len(idx) > 40:
            idx = idx[np.argsort(c[idx])[-40:]]
        a, b, cc = (np.log(seg[idx + k] + 1e-12) for k in range(3))
        den = a - 2 * b + cc
        d = np.where(np.abs(den) > 1e-12, 0.5 * (a - cc) / np.where(den == 0, 1, den), 0.0)
        freqs = (lo + idx + np.clip(d, -0.5, 0.5)) * self.sr / self.nfft
        return freqs, c[idx]

    def frames_between(self, t_lo, t_hi):
        i = bisect.bisect_left(self.frame_starts, t_lo)
        j = bisect.bisect_left(self.frame_starts, t_hi)
        return self.frames[i:j]

    def specs_between(self, t_lo, t_hi):
        i = bisect.bisect_left(self.spec_starts, t_lo)
        j = bisect.bisect_left(self.spec_starts, t_hi)
        return self.specs[i:j]


def _cents(f, g):
    return np.abs(1200.0 * np.log2(np.asarray(f, dtype=np.float64) / g))


def chord_matches(peaks, targets, a4=440.0, tol=30.0, min_explained=0.8, allowed=()):
    """Akkord-Erkennung auf Spektralspitzen: jede Akkordnote muss vorhanden sein (Grundton, oder die Oktave,
    wenn diese nicht bloß ein Oberton einer anderen Akkordnote ist). Im Bereich der Grundtöne darf außerdem
    keine deutliche Spitze übrig bleiben, die sich nicht durch die Obertöne der Akkordnoten (oder noch
    nachklingender Töne aus `allowed`) erklären lässt – sonst klingt ein fremder Ton mit."""
    if peaks is None:
        return False
    freqs, mags = peaks
    if len(freqs) == 0:
        return False
    fs = [midi_to_freq(m, a4) for m in sorted(set(targets))]
    # Auswertung nur im Grundtonbereich: darüber liegen die Obertöne so dicht, dass alles „passt“
    region = freqs <= 2.2 * max(fs)
    freqs, mags = freqs[region], np.asarray(mags, dtype=np.float64)[region]
    if len(freqs) == 0:
        return False
    fund = [bool((_cents(freqs, f) <= tol).any()) for f in fs]
    for i, f in enumerate(fs):
        if fund[i]:
            continue
        if not (_cents(freqs, 2 * f) <= tol).any():
            return False
        for j, fo in enumerate(fs):  # Oktave nur ein Oberton eines anderen (vorhandenen) Akkordtons?
            h = round(2 * f / fo)
            if j != i and fund[j] and h >= 2 and _cents(2 * f, h * fo) <= tol:
                return False
    explained = np.zeros(len(freqs), dtype=bool)
    for f in fs + [midi_to_freq(m, a4) for m in set(allowed) - set(targets)]:
        h = np.maximum(1, np.round(freqs / f))
        explained |= (h <= 8) & (_cents(freqs, h * f) <= tol + h)  # + etwas Inharmonizität der Obertöne
    if (mags[~explained] >= 0.25 * mags.max()).any():  # deutlicher fremder Ton (≥ −12 dB)
        return False
    e = mags ** 2
    return float(e[explained].sum()) >= min_explained * float(e.sum())


def pitch_matches(m, target):
    return m is not None and min(abs(m - target), abs(m - target - 12), abs(m - target + 12)) <= 0.5


def pitch_matches_any(m, targets):
    return any(pitch_matches(m, t) for t in targets)


class ExerciseRun:
    """Ein Durchlauf: Noten-Zeitplan, laufende Bewertung und Endergebnis.
    events: [(Position in Schlägen, Dauer in Schlägen, [(Saite, Bund, tot), ...]), ...]"""

    def __init__(self, events, tuning, bpm, t0, length=None, bars=None, latency_s=0.0, calib=False):
        self.tuning = tuning
        self.bpm = bpm
        self.beat = 60.0 / bpm
        self.t0 = t0
        self.t_first = t0 + COUNT_IN * self.beat
        self.lat = latency_s
        self.calib = calib
        events = sorted(events, key=lambda e: e[0])
        if length is None:
            length = max((p + d for p, d, _n in events), default=0.0)
        self.length = length
        if bars is None:
            bars = [4.0 * i for i in range(max(1, int(math.ceil(length / 4.0 - 1e-9))))]
        self.notes = []
        dists = []
        poss = [e[0] for e in events]
        for i, (pos, dur, nts) in enumerate(events):
            nxt = poss[i + 1] - pos if i + 1 < len(poss) else max(length - pos, 1e-3)
            prv = pos - poss[i - 1] if i else float("inf")
            dists.append(nxt)
            notes = [{"string": st, "fret": f, "dead": bool(d),
                      "midi": None if st is None else tuning[st] + f} for st, f, d in nts]
            self.notes.append({
                "t": self.t_first + pos * self.beat, "gap": min(dur, nxt) * self.beat,
                "half": min(min(prv, nxt) * self.beat / 2.0, 0.45),
                "notes": notes, "string": notes[0]["string"],
                "midis": [x["midi"] for x in notes if x["midi"] is not None and not x["dead"]],
                "judged": False, "label": "", "color": MUTED, "err": None, "pitch_ok": False,
                "tf": 0.0, "points": 0})
        # Töne, die bei Akkorden noch nachklingen dürfen (Let-Ring): je Saite der zuletzt
        # angeschlagene Ton, sofern die Saite nicht neu angeschlagen wird und es nicht zu lange her ist
        ringing = {}
        for n in self.notes:
            hit = {x["string"] for x in n["notes"]}
            n["prev_midis"] = [m for st, (m, t) in ringing.items() if st not in hit and n["t"] - t < 4.0]
            for x in n["notes"]:
                if x["string"] is not None:
                    if x["midi"] is not None and not x["dead"]:
                        ringing[x["string"]] = (x["midi"], n["t"])
                    else:
                        ringing.pop(x["string"], None)
        # typischer Notenabstand (für die Darstellung)
        self.gap = sorted(dists)[len(dists) // 2] * self.beat if dists else self.beat
        self.t_end = self.t_first + length * self.beat
        self.n_beats = COUNT_IN + int(math.ceil(length - 1e-9))
        self.bar_times = [self.t_first + b * self.beat for b in bars]
        self.accents = [k == 0 or (k >= COUNT_IN and any(abs(k - COUNT_IN - b) < 1e-6 for b in bars))
                        for k in range(self.n_beats + 1)]
        self.next_judge = 0
        self.score = 0
        self.streak = 0
        self.best_streak = 0
        self.mult = 1

    # --- Bewertung -----------------------------------------------------------------------------
    def process(self, an):
        done = an.time_done()
        if done is None:
            return
        done -= self.lat
        while self.next_judge < len(self.notes):
            n = self.notes[self.next_judge]
            if done < n["t"] + n["gap"] + n["half"] + 0.08:
                break
            self.judge(n, an)
            self.next_judge += 1

    def judge_chord(self, anchor, gap, targets, an, allowed=()):
        """Akkord: Spektrum der Fenster nach dem Anschlag (Anschlaggeräusch/Strumming übersprungen) prüfen."""
        lat, sw = self.lat, an.swin / an.sr
        lo = anchor + 0.015
        hi = anchor + max(gap - 0.5 * sw, 0.03)
        sel = [pk for _a, _b, pk in an.specs_between(lo + lat, hi + lat)]
        if not any(pk is not None for pk in sel):
            sel = [pk for _a, _b, pk in an.specs_between(lo + lat, lo + lat + 1.0) if pk is not None][:2]
        sel = [pk for pk in sel if pk is not None]
        if not sel:
            return False
        hits = sum(1 for pk in sel if chord_matches(pk, targets, an.a4, allowed=allowed))
        return hits >= max(1, math.ceil(0.3 * len(sel)))

    def judge(self, n, an):
        t, gap, half, lat, wd = n["t"], n["gap"], n["half"], self.lat, an.win_s
        cands = [o - lat for o in an.onsets if t - half <= o - lat < t + half]
        onset = min(cands, key=lambda o: abs(o - t)) if cands else None
        targets = n["midis"]

        if self.calib or not targets:  # Kalibrierung / nur gedämpfte Noten (x): nur Rhythmus
            pitch_ok = True
        else:
            if onset is None:
                # Legato (Hammer-on/Pull-off): kein Anschlag, aber der neue Ton erscheint stabil
                run_len = 0
                for a, _b, m in an.frames_between(t - half - 0.5 * wd + lat, t + half + lat):
                    run_len = run_len + 1 if pitch_matches_any(m, targets) else 0
                    if run_len == 1:
                        first = a
                    if run_len >= 3:
                        onset = (first - lat) + 0.4 * wd
                        break
            anchor = onset if onset is not None else t
            if len(set(targets)) >= 2 and an.spectra:
                pitch_ok = self.judge_chord(anchor, gap, targets, an, n["prev_midis"])
            else:
                fr = [(a - lat, b - lat, m) for a, b, m in
                      an.frames_between(anchor - 0.005 + lat, anchor + gap + lat)
                      if b - lat <= anchor + gap + 0.5 * wd]
                if not fr:
                    fr = [(a - lat, b - lat, m) for a, b, m in
                          an.frames_between(anchor - 0.005 + lat, anchor + lat + 1.0)][:1]
                hits = sum(1 for _a, _b, m in fr if pitch_matches_any(m, targets))
                pitch_ok = hits >= 2 or (len(fr) <= 2 and hits >= 1)

        if onset is None:
            # kein neuer Anschlag und kein stabiler Legato-Ton (nur Nachklingen / Übersprechen)
            n.update(label="Verpasst", color=RED, tf=0.0, pitch_ok=False)
        else:
            e = onset - t
            n["err"] = e
            tf, label, color = 0.1, "zu früh" if e < 0 else "zu spät", ORANGE
            for lim, lab, frac, col in TIMING_GRADES:
                if abs(e) <= lim:
                    tf, label, color = frac, lab, col
                    if lab != "Perfekt":
                        label += " (früh)" if e < 0 else " (spät)"
                    break
            n.update(tf=tf, pitch_ok=pitch_ok)
            if pitch_ok:
                n.update(label=label, color=color)
            else:
                n.update(label="falscher Ton", color=RED)

        good = n["pitch_ok"] and n["tf"] >= 0.4
        self.streak = self.streak + 1 if good else 0
        self.best_streak = max(self.best_streak, self.streak)
        self.mult = 1 + min(3, self.streak // 8)
        pts = (50 if n["pitch_ok"] else 0) + 50 * n["tf"]
        n["points"] = int(round(pts * self.mult))
        self.score += n["points"]
        n["judged"] = True

    # --- Auswertung ----------------------------------------------------------------------------
    @property
    def finished(self):
        return self.next_judge >= len(self.notes)

    def summary(self):
        judged = [n for n in self.notes if n["judged"]]
        cnt = max(1, len(judged))
        notes_pct = 100.0 * sum(1 for n in judged if n["pitch_ok"]) / cnt
        rhythm_pct = 100.0 * sum(n["tf"] for n in judged) / cnt
        errs = [n["err"] for n in judged if n["err"] is not None and n["pitch_ok"]]
        counts = {}
        for n in judged:
            key = n["label"].split(" (")[0]
            counts[key] = counts.get(key, 0) + 1
        total = (notes_pct + rhythm_pct) / 2.0
        grade = next(g for lim, g in GRADES if total >= lim)
        return {"notes_pct": notes_pct, "rhythm_pct": rhythm_pct, "total_pct": total, "grade": grade,
                "score": self.score, "best_streak": self.best_streak, "counts": counts,
                "mean_err_ms": 1000.0 * sum(errs) / len(errs) if errs else None,
                "errs": [n["err"] for n in judged if n["err"] is not None], "n": len(judged)}


def load_scores():
    try:
        with open(SCORES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_scores(data):
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        tmp = SCORES_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        os.replace(tmp, SCORES_FILE)
    except Exception:
        pass


EX_HISTORY_FILE = os.path.join(CONFIG_DIR, "exercise_history.json")


def load_ex_history():
    try:
        with open(EX_HISTORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [r for r in data if isinstance(r, dict) and "group" in r]
    except Exception:
        return []


def save_ex_history(runs):
    try:
        os.makedirs(CONFIG_DIR, exist_ok=True)
        tmp = EX_HISTORY_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(runs, f, ensure_ascii=False)
        os.replace(tmp, EX_HISTORY_FILE)
    except Exception:
        pass


def ex_group(kind, npb):
    """Statistik-Gruppe: eingebaute Übung + Notenwert, bzw. das Guitar-Pro-Muster."""
    return kind if kind.startswith(GP_PREFIX) else f"{kind}|{npb}"


def ex_group_from_score_key(key):
    """Bestwert-Schlüssel → (Gruppe, BPM)."""
    try:
        if key.startswith(GP_PREFIX):
            kind, bpm, _reps = key.rsplit("|", 2)
            return kind, int(bpm)
        kind, _strings, bpm, npb, _reps = key.split("|")
        return f"{kind}|{npb}", int(bpm)
    except ValueError:
        return None, None


def ex_group_name(group, patterns, fallback=None):
    if group.startswith(GP_PREFIX):
        pid = group[len(GP_PREFIX):]
        p = next((x for x in patterns if x["id"] == pid), None)
        return "♫ " + (p["name"] if p else fallback or pid.split("|")[0])
    kind, _, npb = group.partition("|")
    name = tr(dict(EX_KINDS).get(kind, kind)).split(" (")[0]
    try:
        nv = tr(dict(NOTE_VALUES)[int(npb)]).split(" (")[0]
    except (KeyError, ValueError):
        return name
    return f"{name} · {nv}"


def fmt_date(stamp):
    """'2026-12-12 10:30' bzw. '2026-12-12' → kurzes Datum in der aktuellen Sprache."""
    try:
        t = time.strptime(stamp[:10], "%Y-%m-%d")
    except (ValueError, TypeError):
        return "–"
    return time.strftime({"en": "%m/%d/%y", "pt": "%d/%m/%y", "fr": "%d/%m/%y", "ar": "%d/%m/%y"}.get(LANG, "%d.%m.%y"), t)


def styled_spin(parent, var, lo, hi, width=5, command=None, inc=1):
    sp = tk.Spinbox(parent, from_=lo, to=hi, increment=inc, textvariable=var, width=width, command=command,
                    bg=PANEL, fg=FG, buttonbackground=PANEL2, insertbackground=FG, relief="flat",
                    font=("Segoe UI", 11))
    if command:
        sp.bind("<FocusOut>", lambda e: command())
        sp.bind("<Return>", lambda e: command())
    return sp


class ExerciseView:
    def __init__(self, app, parent):
        self.app = app
        s = app.settings
        self.frame = ttk.Frame(parent)
        self.metro = Metronome()
        self.run = None
        self.analyzer = None
        self.queue = None
        self.result = None  # (summary, Zusatztext)
        self.message = None
        self.scores = load_scores()
        self.patterns = load_patterns()
        self.runs = load_ex_history()
        if s["ex_kind"].startswith(GP_PREFIX) and self.pattern() is None:
            s["ex_kind"] = EX_KINDS[0][0]

        row1 = ttk.Frame(self.frame)
        row1.pack(fill="x", padx=16, pady=(16, 0))
        ttk.Label(row1, text=tr("Übung:")).pack(side="left")
        self.kind_var = tk.StringVar(value=self.kind_label(s["ex_kind"]))
        self.kind_cb = ttk.Combobox(row1, textvariable=self.kind_var, state="readonly", width=42)
        self.kind_cb.pack(side="left", padx=(8, 4))
        self.kind_cb.bind("<<ComboboxSelected>>", lambda e: self.on_option())
        ttk.Button(row1, text=tr("GP5 importieren …"), command=self.import_gp).pack(side="left", padx=4)
        self.del_btn = ttk.Button(row1, text="✕", width=3, command=self.delete_pattern)
        self.del_btn.pack(side="left", padx=(0, 20))
        ttk.Label(row1, text=tr("Stimmung:")).pack(side="left")
        self.tuning_var = tk.StringVar(value=tuning_label(s["tuning"]))
        self.tuning_cb = ttk.Combobox(row1, textvariable=self.tuning_var, values=[tuning_label(k) for k in TUNINGS],
                                      state="readonly", width=34)
        self.tuning_cb.pack(side="left", padx=8)
        self.tuning_cb.bind("<<ComboboxSelected>>", lambda e: self.on_tuning())

        row2 = ttk.Frame(self.frame)
        row2.pack(fill="x", padx=16, pady=(10, 0))
        ttk.Label(row2, text=tr("Tempo:")).pack(side="left")
        self.bpm_var = tk.StringVar(value=str(s["ex_bpm"]))
        ttk.Button(row2, text="−5", width=3, command=lambda: self.bump_bpm(-5)).pack(side="left", padx=(8, 2))
        styled_spin(row2, self.bpm_var, 30, 260, 4, self.on_option).pack(side="left", padx=2)
        ttk.Button(row2, text="+5", width=3, command=lambda: self.bump_bpm(5)).pack(side="left", padx=(2, 4))
        ttk.Label(row2, text="BPM").pack(side="left", padx=(0, 20))
        ttk.Label(row2, text=tr("Notenwert:")).pack(side="left")
        self.npb_names = [tr(n) for _v, n in NOTE_VALUES]
        self.npb_var = tk.StringVar(value=tr(dict(NOTE_VALUES).get(s["ex_npb"], NOTE_VALUES[1][1])))
        self.npb_cb = ttk.Combobox(row2, textvariable=self.npb_var, values=self.npb_names, state="readonly", width=24)
        self.npb_cb.pack(side="left", padx=(8, 20))
        self.npb_cb.bind("<<ComboboxSelected>>", lambda e: self.on_option())
        ttk.Label(row2, text=tr("Startbund:")).pack(side="left")
        self.fret_var = tk.StringVar(value=str(s["ex_start_fret"]))
        self.fret_spin = styled_spin(row2, self.fret_var, 1, 15, 3, self.on_option)
        self.fret_spin.pack(side="left", padx=(8, 20))
        ttk.Label(row2, text=tr("Durchgänge:")).pack(side="left")
        self.reps_var = tk.StringVar(value=str(s["ex_reps"]))
        styled_spin(row2, self.reps_var, 1, 12, 3, self.on_option).pack(side="left", padx=8)

        self.canvas = tk.Canvas(self.frame, bg=PANEL, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=16, pady=12)
        self.canvas.bind("<Configure>", lambda e: self.redraw())

        row3 = ttk.Frame(self.frame)
        row3.pack(fill="x", padx=16, pady=(0, 16))
        self.start_btn = ttk.Button(row3, text=tr("▶  Start  (Leertaste)"), style="Accent.TButton",
                                    command=self.toggle)
        self.start_btn.pack(side="left")
        ttk.Button(row3, text=tr("Latenz kalibrieren"), command=self.start_calibration).pack(side="left", padx=8)
        ttk.Label(row3, text=tr("Latenz-Ausgleich:")).pack(side="left", padx=(8, 0))
        self.lat_var = tk.StringVar(value=f"{s['latency_ms']:.0f}")
        styled_spin(row3, self.lat_var, -200, 500, 4, self.on_option).pack(side="left", padx=6)
        ttk.Label(row3, text="ms").pack(side="left")
        self.click_var = tk.BooleanVar(value=s["ex_click"])
        ttk.Checkbutton(row3, text=tr("Klick"), variable=self.click_var, command=self.on_option).pack(
            side="left", padx=(20, 6))
        self.vol_var = tk.DoubleVar(value=s["ex_click_vol"])
        ttk.Scale(row3, from_=0.05, to=1.0, variable=self.vol_var, length=110,
                  command=lambda v: self.on_option()).pack(side="left")
        # Band-Modus (Karaoke): übrige Spuren der Guitar-Pro-Datei spielen mit
        self.band_cache = None  # (Schlüssel, ein gerenderter Durchgang)
        self.band_tried = set()  # Muster, deren Begleitspuren schon nachzuladen versucht wurden
        self.band_btn = ttk.Button(row3, command=self.toggle_band)
        self.band_btn.pack(side="left", padx=(24, 6))
        self.band_vol_var = tk.DoubleVar(value=s["ex_band_vol"])
        self.band_scale = ttk.Scale(row3, from_=0.0, to=1.0, variable=self.band_vol_var, length=110,
                                    command=lambda v: self.on_band_vol())
        self.band_scale.pack(side="left")
        self.best_text = ""
        self.fill_kinds()
        self.update_mode()
        self.update_best_label()

    # --- Übungsliste / Guitar-Pro-Muster ---------------------------------------------------------
    def pattern(self, kind=None):
        kind = kind or self.app.settings["ex_kind"]
        if not kind.startswith(GP_PREFIX):
            return None
        pid = kind[len(GP_PREFIX):]
        return next((p for p in self.patterns if p["id"] == pid), None)

    def kind_label(self, kind):
        p = self.pattern(kind)
        if p is not None:
            return "♫ " + p["name"]
        return tr(dict(EX_KINDS).get(kind, EX_KINDS[0][1]))

    def kind_from_label(self, label):
        for k, n in EX_KINDS:
            if tr(n) == label:
                return k
        for p in self.patterns:
            if "♫ " + p["name"] == label:
                return GP_PREFIX + p["id"]
        return None

    def fill_kinds(self):
        self.kind_cb.configure(values=[tr(n) for _k, n in EX_KINDS] + ["♫ " + p["name"] for p in self.patterns])
        self.kind_var.set(self.kind_label(self.app.settings["ex_kind"]))

    def update_mode(self):
        """Bei Guitar-Pro-Mustern kommen Stimmung, Rhythmus und Bünde aus der Datei."""
        p = self.pattern()
        gp = p is not None
        self.npb_cb.configure(state="disabled" if gp else "readonly")
        self.fret_spin.configure(state="disabled" if gp else "normal")
        self.tuning_cb.configure(state="disabled" if gp else "readonly")
        self.del_btn.configure(state="normal" if gp else "disabled")
        if gp:
            self.tuning_var.set(tr("Aus Datei: {tuning}", tuning=tuning_text(p["tuning"], self.app.settings["naming"])))
        else:
            self.tuning_var.set(tuning_label(self.app.settings["tuning"]))
        self.style_band_btn()

    # --- Band-Modus (Karaoke) --------------------------------------------------------------------
    def backing(self, p=None):
        """Begleitspuren des gewählten Musters (None/leer = keine Band möglich).
        Ältere Importe ohne Begleitspuren werden aus der Originaldatei nachgeladen, falls sie noch da ist."""
        p = p or self.pattern()
        if p is None:
            return None
        if "backing" not in p and p["id"] not in self.band_tried:
            self.band_tried.add(p["id"])
            path = os.path.join(self.app.settings.get("gp_dir") or "", p.get("file", ""))
            if os.path.isfile(path):
                try:
                    fresh = next((x for x in parse_guitar_pro(path) if x["id"] == p["id"]), None)
                except Exception:  # noqa: BLE001
                    fresh = None
                if fresh is not None:
                    p["backing"] = fresh["backing"]
                    save_patterns(self.patterns)
        return p.get("backing")

    def band_available(self):
        return bool(self.backing())

    def band_on(self):
        return bool(self.app.settings["ex_band"]) and self.band_available()

    def style_band_btn(self):
        avail = self.band_available()
        on = avail and self.app.settings["ex_band"]
        self.band_btn.configure(text=tr("♫ Band: an  (B)") if on else tr("♫ Band: aus  (B)"),
                                style="Accent.TButton" if on else "TButton",
                                state="normal" if avail else "disabled")
        self.band_scale.state(["!disabled"] if avail else ["disabled"])

    def band_volume(self):
        return float(self.app.settings["ex_band_vol"]) if self.band_on() else 0.0

    def toggle_band(self):
        if not self.band_available():
            return
        s = self.app.settings
        s["ex_band"] = not s["ex_band"]
        self.app.save_later()
        self.style_band_btn()
        run = self.run
        if run is not None and not run.calib and s["ex_band"] and self.metro.active and self.metro.backing is None:
            sig = self.band_signal(run.bpm)  # während des Durchgangs eingeschaltet
            if sig is not None:
                self.metro.backing = (sig, run.t_first)
        self.metro.backing_vol = self.band_volume()
        self.metro.count_vol = float(s["ex_click_vol"]) if self.band_on() else 0.0
        if self.run is None:
            self.redraw()

    def on_band_vol(self):
        s = self.app.settings
        s["ex_band_vol"] = round(float(self.band_vol_var.get()), 2)
        self.metro.backing_vol = self.band_volume()
        self.app.save_later()

    def band_signal(self, bpm):
        """Begleitung für den gewählten Durchgang rendern (Ergebnis wird je Muster/Tempo zwischengespeichert)."""
        p = self.pattern()
        tracks = self.backing(p)
        if not tracks:
            return None
        s = self.app.settings
        sr = self.metro.sr
        key = (id(p), bpm, s["a4"], sr)
        if self.band_cache is None or self.band_cache[0] != key:
            msg = self.message
            self.message = tr("Begleitung wird vorbereitet …")
            self.redraw()
            self.canvas.update_idletasks()
            try:
                one = render_backing(tracks, bpm, float(p["length"]), sr, s["a4"])
            except Exception as e:  # noqa: BLE001
                self.message = tr("Begleitung konnte nicht erzeugt werden: {err}", err=e)
                return None
            self.message = msg
            self.band_cache = (key, one)
        return backing_signal(self.band_cache[1], float(p["length"]), s["ex_reps"], bpm, sr)

    def import_gp(self):
        from tkinter import filedialog
        if self.run is not None:
            self.stop(aborted=True)
        s = self.app.settings
        path = filedialog.askopenfilename(
            parent=self.frame, title=tr("Guitar-Pro-Datei öffnen"), initialdir=s.get("gp_dir") or None,
            filetypes=[(tr("Guitar Pro 3–5"), "*.gp5 *.gp4 *.gp3"), (tr("Alle Dateien"), "*.*")])
        if not path:
            return
        s["gp_dir"] = os.path.dirname(path)
        self.result = None
        ext = os.path.splitext(path)[1].lower()
        try:
            cands = parse_guitar_pro(path)
        except Exception as e:  # noqa: BLE001
            if ext in (".gp", ".gpx"):
                self.message = tr("Nur Guitar-Pro-3/4/5-Dateien werden unterstützt. In Guitar Pro über "
                                  "„Datei › Exportieren › Guitar Pro 5“ speichern.")
            else:
                self.message = tr("Datei konnte nicht gelesen werden: {err}", err=e)
            self.redraw()
            return
        if not cands:
            self.message = tr("Keine Gitarrenspur mit Noten gefunden.")
            self.redraw()
            return
        p = cands[0] if len(cands) == 1 else self.choose_track(cands)
        if p is None:
            return
        self.patterns = [x for x in self.patterns if x["id"] != p["id"]] + [p]
        save_patterns(self.patterns)
        s["ex_kind"] = GP_PREFIX + p["id"]
        self.bpm_var.set(str(max(30, min(260, p["bpm"]))))
        self.fill_kinds()
        self.update_mode()
        self.on_option()
        n_notes = sum(len(e[2]) for e in p["events"])
        self.message = tr("„{name}“ importiert: {n} Noten, {bars} Takte, {strings} Saiten ({tuning}), Tempo {bpm} BPM.",
                          name=p["name"], n=n_notes, bars=len(p["bars"]), strings=len(p["tuning"]),
                          tuning=tuning_text(p["tuning"], s["naming"]), bpm=p["bpm"])
        self.app.save()
        self.redraw()

    def choose_track(self, cands):
        """Kleiner Dialog: welche Spur soll importiert werden?"""
        top = tk.Toplevel(self.frame)
        top.title(tr("Spur wählen"))
        top.configure(bg=BG)
        top.transient(self.frame.winfo_toplevel())
        top.resizable(False, False)
        ttk.Label(top, text=tr("Die Datei enthält mehrere Spuren. Welche möchtest du üben?")).pack(
            padx=16, pady=(14, 8), anchor="w")
        lb = tk.Listbox(top, bg=PANEL, fg=FG, selectbackground=ACCENT, selectforeground="white", relief="flat",
                        highlightthickness=0, font=("Segoe UI", 11), height=min(10, len(cands)), width=56,
                        activestyle="none")
        for p in cands:
            lb.insert("end", f"{p['track']}   ({len(p['tuning'])} {tr('Saiten')}: {tuning_text(p['tuning'])})")
        lb.selection_set(0)
        lb.pack(padx=16, pady=4)
        chosen = {"p": None}

        def ok(_e=None):
            sel = lb.curselection()
            if sel:
                chosen["p"] = cands[sel[0]]
            top.destroy()

        bf = ttk.Frame(top)
        bf.pack(fill="x", padx=16, pady=(8, 14))
        ttk.Button(bf, text=tr("Abbrechen"), command=top.destroy).pack(side="right")
        ttk.Button(bf, text="OK", style="Accent.TButton", command=ok).pack(side="right", padx=8)
        lb.bind("<Double-Button-1>", ok)
        top.bind("<Return>", ok)
        top.bind("<Escape>", lambda e: top.destroy())
        top.grab_set()
        lb.focus_set()
        top.wait_window()
        return chosen["p"]

    def delete_pattern(self):
        from tkinter import messagebox
        p = self.pattern()
        if p is None:
            return
        if not messagebox.askyesno(tr("Muster entfernen"), tr("„{name}“ aus der Übungsliste entfernen?", name=p["name"]),
                                   parent=self.frame):
            return
        self.patterns = [x for x in self.patterns if x["id"] != p["id"]]
        save_patterns(self.patterns)
        self.app.settings["ex_kind"] = EX_KINDS[0][0]
        self.fill_kinds()
        self.update_mode()
        self.message = None
        self.on_option()

    def make_plan(self):
        """(Ereignisse, Stimmung, Länge in Schlägen, Taktanfänge) für die aktuelle Auswahl."""
        s = self.app.settings
        p = self.pattern()
        if p is not None:
            events, length, bars = pattern_events(p, s["ex_reps"])
            return events, list(p["tuning"]), length, bars
        tuning = TUNINGS[s["tuning"]]
        notes = build_exercise(s["ex_kind"], tuning, s["ex_start_fret"], s["ex_reps"])
        return events_from_notes(notes, s["ex_npb"]), tuning, len(notes) / s["ex_npb"], None

    # --- Einstellungen -------------------------------------------------------------------------
    @staticmethod
    def _int(var, lo, hi, default):
        try:
            v = int(float(str(var.get()).replace(",", ".")))
        except ValueError:
            v = default
        v = max(lo, min(hi, v))
        var.set(str(v))
        return v

    def bump_bpm(self, d):
        self.bpm_var.set(str(self._int(self.bpm_var, 30, 260, 80) + d))
        self.on_option()

    def on_option(self):
        s = self.app.settings
        kind = self.kind_from_label(self.kind_var.get()) or s["ex_kind"]
        if kind != s["ex_kind"]:
            s["ex_kind"] = kind
            self.message = None
            self.update_mode()
        s["ex_bpm"] = self._int(self.bpm_var, 30, 260, s["ex_bpm"])
        s["ex_npb"] = next((v for v, n in NOTE_VALUES if tr(n) == self.npb_var.get()), s["ex_npb"])
        s["ex_start_fret"] = self._int(self.fret_var, 1, 15, s["ex_start_fret"])
        s["ex_reps"] = self._int(self.reps_var, 1, 12, s["ex_reps"])
        s["latency_ms"] = float(self._int(self.lat_var, -200, 500, int(s["latency_ms"])))
        s["ex_click"] = bool(self.click_var.get())
        s["ex_click_vol"] = round(float(self.vol_var.get()), 2)
        self.metro.volume = self.click_volume()
        if self.run is not None and not self.run.calib:
            self.metro.count_vol = float(s["ex_click_vol"]) if self.band_on() else 0.0
        self.app.save_later()
        self.update_best_label()
        if self.run is None:
            self.redraw()

    def on_tuning(self):
        self.app.settings["tuning"] = tuning_from_label(self.tuning_var.get())
        self.app.save()
        self.app.tuner.tuning_var.set(self.tuning_var.get())
        self.app.tuner.build_strings()
        self.app.trainer.redraw()
        self.on_option()

    def sync_tuning(self):
        self.update_mode()
        if self.run is None:
            self.redraw()

    def click_volume(self):
        s = self.app.settings
        return float(s["ex_click_vol"]) if s["ex_click"] else 0.0

    def score_key(self):
        s = self.app.settings
        if self.pattern() is not None:
            return f"{s['ex_kind']}|{s['ex_bpm']}|{s['ex_reps']}"
        return f"{s['ex_kind']}|{len(TUNINGS[s['tuning']])}|{s['ex_bpm']}|{s['ex_npb']}|{s['ex_reps']}"

    def update_best_label(self):
        b = self.scores.get(self.score_key())
        self.best_text = (tr("Bestwert: {score} Punkte · {grade}", score=fmt_int(b["score"]), grade=b["grade"]) if b
                          else tr("Noch kein Bestwert bei diesen Einstellungen"))

    # --- Ablauf --------------------------------------------------------------------------------
    def toggle(self):
        if self.run is not None:
            self.stop(aborted=True)
        else:
            self.start()

    def clock(self):
        if self.metro.active:
            return self.metro.time()
        return self.app.engine.stream.time

    def start_calibration(self):
        if self.run is not None:
            self.stop(aborted=True)
        self.start(calib=True)

    def start(self, calib=False):
        self.on_option()
        s = self.app.settings
        eng = self.app.engine
        self.result = None
        if not eng.running:
            self.message = tr("Kein Audio-Eingang aktiv – bitte unter Optionen ein Gerät wählen.")
            self.redraw()
            return
        if calib:
            events, tuning, length, bars = events_from_notes([(None, None)] * 8, 1), TUNINGS[s["tuning"]], 8, None
            bpm = 80
            fmin = FREQ_MIN
        else:
            events, tuning, length, bars = self.make_plan()
            bpm = s["ex_bpm"]
            lowest = min((tuning[st] + f for _p, _d, nts in events for st, f, _x in nts), default=min(tuning))
            fmin = max(FREQ_MIN * 0.9, midi_to_freq(lowest - 2, s["a4"]))
        has_chords = not calib and any(
            len({tuning[st] + f for st, f, dead in nts if st is not None and not dead}) >= 2 for _p, _d, nts in events)
        self.analyzer = PlayAnalyzer(eng.sr, fmin, s["gate_db"], s["a4"], spectra=has_chords)
        self.queue = queue.SimpleQueue()
        q = self.queue
        self.message = None
        if not self.metro.open(output_device_candidates(s)):
            self.message = tr("Klick-Ausgabe konnte nicht geöffnet werden ({err}) – ohne Klick.", err=self.metro.error)
        self.metro.volume = self.click_volume() if not calib else max(0.3, float(s["ex_click_vol"]))
        band = None
        if not calib and self.band_on() and self.metro.active:
            band = self.band_signal(bpm)
        self.metro.backing_vol = self.band_volume() if band is not None else 0.0
        # mit Band, aber ohne Klick: wenigstens den Vorzähler hören
        self.metro.count_vol = float(s["ex_click_vol"]) if band is not None else 0.0
        t0 = self.clock() + 0.6
        lat = 0.0 if calib else s["latency_ms"] / 1000.0
        self.run = ExerciseRun(events, tuning, bpm, t0, length, bars, lat, calib)
        self.metro.backing = None if band is None else (band, self.run.t_first)
        self.metro.schedule = (t0, self.run.beat, self.run.n_beats, self.run.accents)
        eng.listener = lambda x, adc: q.put((x, adc))
        self.start_btn.configure(text=tr("■  Stopp  (Leertaste)"))

    def stop(self, aborted=False):
        self.app.engine.listener = None
        self.metro.close()
        run, self.run = self.run, None
        self.start_btn.configure(text=tr("▶  Start  (Leertaste)"))
        if run is None:
            return
        if aborted:
            self.message = tr("Abgebrochen.")
        elif run.calib:
            self.finish_calibration(run)
        else:
            self.finish_exercise(run)
        self.redraw()

    def finish_exercise(self, run):
        summ = run.summary()
        key = self.score_key()
        best = self.scores.get(key)
        extra, record = "", False
        if best is None or summ["score"] > best["score"]:
            if best is not None:
                extra, record = tr("Neuer Rekord!  (vorher {score} Punkte)", score=fmt_int(best["score"])), True
            self.scores[key] = {"score": summ["score"], "grade": summ["grade"],
                                "notes_pct": round(summ["notes_pct"], 1), "rhythm_pct": round(summ["rhythm_pct"], 1),
                                "date": time.strftime("%Y-%m-%d")}
            save_scores(self.scores)
        else:
            extra = tr("Bestwert: {score} Punkte ({grade})", score=fmt_int(best["score"]), grade=best["grade"])
        self.result = (summ, extra, record)
        self.update_best_label()
        self.record_run(run, summ)

    def record_run(self, run, summ):
        """Abgeschlossenen Durchgang für die Statistik speichern."""
        s = self.app.settings
        p = self.pattern()
        ns = len(run.tuning)
        per_n, per_ok = [0] * ns, [0] * ns  # Index 0 = Saite 1 (höchste)
        for n in run.notes:
            if not n["judged"]:
                continue
            clean = n["pitch_ok"] and n["tf"] >= 0.4
            for nt in n["notes"]:
                if nt["string"] is not None:
                    k = ns - 1 - nt["string"]
                    per_n[k] += 1
                    per_ok[k] += clean
        self.runs.append({
            "date": time.strftime("%Y-%m-%d %H:%M"), "group": ex_group(s["ex_kind"], s["ex_npb"]),
            "name": p["name"] if p else None, "bpm": s["ex_bpm"], "reps": s["ex_reps"], "strings": ns,
            "score": summ["score"], "grade": summ["grade"], "notes_pct": round(summ["notes_pct"], 1),
            "rhythm_pct": round(summ["rhythm_pct"], 1), "total_pct": round(summ["total_pct"], 1),
            "mean_err_ms": None if summ["mean_err_ms"] is None else round(summ["mean_err_ms"], 1),
            "n": summ["n"], "secs": round(run.t_end - run.t_first, 1), "per_n": per_n, "per_ok": per_ok})
        save_ex_history(self.runs)

    def finish_calibration(self, run):
        errs = sorted(n["err"] for n in run.notes if n["err"] is not None)
        if len(errs) < 5:
            self.message = tr("Kalibrierung fehlgeschlagen: nur {n} von 8 Anschlägen erkannt. "
                              "Lauter spielen oder die Empfindlichkeit unter Optionen anpassen.", n=len(errs))
            return
        med = errs[len(errs) // 2]
        spread = sorted(abs(e - med) for e in errs)[len(errs) // 2]
        ms = int(round(med * 1000))
        self.app.settings["latency_ms"] = float(ms)
        self.app.settings["latency_calibrated"] = True
        self.lat_var.set(str(ms))
        self.app.save()
        txt = tr("Latenz-Ausgleich auf {ms} ms gesetzt ({n} von 8 Anschlägen erkannt).", ms=ms, n=len(errs))
        if spread > 0.03:
            txt += tr("  Die Anschläge waren recht unregelmäßig – am besten nochmal kalibrieren.")
        self.message = txt

    def update(self, db):
        run = self.run
        if run is None:
            return
        if not self.app.engine.running:
            self.stop(aborted=True)
            self.message = tr("Audio-Eingang wurde beendet.")
            return
        an = self.analyzer
        try:
            while True:
                x, adc = self.queue.get_nowait()
                an.feed(x, adc)
        except queue.Empty:
            pass
        run.process(an)
        now = self.clock()
        if run.finished or now > run.t_end + 2.5:
            while not run.finished:  # Rest bewerten (z. B. Eingang hängt hinterher)
                run.judge(run.notes[run.next_judge], an)
                run.next_judge += 1
            if now >= run.t_end + 0.3:
                self.stop()
                return
        self.redraw(now)

    # --- Zeichnen ------------------------------------------------------------------------------
    def preview_run(self):
        events, tuning, length, bars = self.make_plan()
        return ExerciseRun(events, tuning, self.app.settings["ex_bpm"], 0.0, length, bars)

    def redraw(self, now=None):
        c = self.canvas
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w < 200 or h < 150:
            return
        run = self.run
        live = run is not None
        if not live:
            run = self.preview_run()
            now = run.t_first - 1.5 * run.gap
        s = self.app.settings
        tuning = run.tuning
        ns = len(tuning)

        hud_h = 58
        left = 64
        lane_top, lane_bot = hud_h + 34, h - 46
        sp = (lane_bot - lane_top) / max(1, ns - 1)
        y_of = lambda si: lane_top + (ns - 1 - si) * sp  # noqa: E731
        play_x = left + (w - left) * 0.22
        spacing = max(52.0, min(96.0, w / 15.0))
        pps = spacing / run.gap
        x_of = lambda t: play_x + (t - now) * pps  # noqa: E731
        r = max(9.0, min(sp * 0.38, 18.0))

        # Saiten
        for si, m in enumerate(tuning):
            y = y_of(si)
            c.create_line(left, y, w - 8, y, fill=BORDER, width=1 + (ns - 1 - si) * 0.25 if ns <= 8 else 1)
            c.create_text(left - 14, y, text=note_name(m, s["naming"]), fill=MUTED,
                          font=font_px(max(11, min(16, sp * 0.5)), "bold"))

        # Schlag- und Taktlinien
        k_lo = max(0, int((now - run.t0 - (play_x - left) / pps) / run.beat))
        k_hi = min(run.n_beats, int((now - run.t0 + (w - play_x) / pps) / run.beat) + 1)
        for k in range(k_lo, k_hi + 1):
            x = x_of(run.t0 + k * run.beat)
            if left < x < w - 8:
                c.create_line(x, lane_top - 14, x, lane_bot + 14, fill="#363a44", width=1)
                if k < COUNT_IN:
                    c.create_text(x, lane_top - 22, text=str(k + 1), fill=MUTED, font=font_px(12, "bold"))

        for tb in run.bar_times:
            x = x_of(tb)
            if left < x < w - 8:
                c.create_line(x, lane_top - 14, x, lane_bot + 14, fill="#4a4f5c", width=2)

        # Spiellinie
        c.create_line(play_x, lane_top - 18, play_x, lane_bot + 18, fill=ACCENT, width=3)

        # Noten
        fpx = font_px(r * 1.15, "bold")
        for n in run.notes:
            x = x_of(n["t"])
            if x < left - r or x > w + r:
                continue
            if n["string"] is None:  # Kalibrierung: Schlag-Marker über alle Saiten
                col = n["color"] if n["judged"] else FG
                c.create_rectangle(x - 5, lane_top, x + 5, lane_bot, fill=col, outline="")
                if n["judged"]:
                    lab = tr("erkannt") if n["err"] is not None else tr("nicht erkannt")
                    c.create_text(x, lane_top - 22, text=lab, fill=col, font=font_px(12, "bold"))
                continue
            current = live and not n["judged"] and abs(now - n["t"]) < max(n["half"], 0.03)
            if n["judged"]:
                fill, txt, outline = n["color"], "#14161a", ""
            elif current:
                fill, txt, outline = ACCENT, "white", "white"
            else:
                fill, txt, outline = PANEL2, FG, ACCENT
            for nt in n["notes"]:
                y = y_of(nt["string"])
                c.create_oval(x - r, y - r, x + r, y + r, fill=fill, outline=outline, width=2)
                c.create_text(x, y, text="x" if nt["dead"] else str(nt["fret"]), fill=txt, font=fpx)
            if n["judged"] and n["label"] and x > left:
                y = y_of(max(nt["string"] for nt in n["notes"]))
                c.create_text(x, y - r - 9, text=tr(n["label"].split(" (")[0]), fill=n["color"],
                              font=font_px(max(10, r * 0.75), "bold"))

        # HUD
        self.draw_hud(run, live, now, w, hud_h)

        # Fortschritt
        frac = clamp01((now - run.t_first) / max(1e-6, run.t_end - run.t_first)) if live else 0.0
        c.create_rectangle(left, h - 18, w - 8, h - 12, fill=PANEL2, outline="")
        c.create_rectangle(left, h - 18, left + (w - 8 - left) * frac, h - 12, fill=ACCENT, outline="")

        # Vorzähler groß
        if live and now < run.t_first:
            k = int(math.floor((now - run.t0) / run.beat))
            txt = tr("Bereit …") if k < 0 else str(min(COUNT_IN, k + 1))
            c.create_text(w / 2 + 40, (lane_top + lane_bot) / 2, text=txt, fill=YELLOW,
                          font=font_px(min(h * 0.3, 150) if k >= 0 else h * 0.08, "bold"))

        if not live:
            self.draw_idle_overlay(w, h)

    def draw_hud(self, run, live, now, w, hud_h):
        c = self.canvas
        judged = [n for n in run.notes if n["judged"]]
        cnt = len(judged)
        if run.calib:
            c.create_text(20, 30, anchor="w", fill=FG, font=font_px(20, "bold"),
                          text=tr("Latenz-Kalibrierung: nach den 4 Vorzählern 8× im Takt anschlagen"))
            return
        c.create_text(20, 22, anchor="w", text=tr("PUNKTE"), fill=MUTED, font=font_px(11, "bold"))
        c.create_text(20, 44, anchor="w", text=fmt_int(run.score), fill=FG,
                      font=font_px(26, "bold"))
        mcol = [MUTED, ACCENT, ORANGE, YELLOW][run.mult - 1]
        c.create_text(190, 22, anchor="w", text=tr("MULTIPLIKATOR"), fill=MUTED, font=font_px(11, "bold"))
        c.create_text(190, 44, anchor="w", text=f"×{run.mult}", fill=mcol, font=font_px(26, "bold"))
        c.create_text(340, 22, anchor="w", text=tr("SERIE"), fill=MUTED, font=font_px(11, "bold"))
        c.create_text(340, 44, anchor="w", text=str(run.streak), fill=FG, font=font_px(26, "bold"))
        if cnt:
            notes_pct = 100.0 * sum(1 for n in judged if n["pitch_ok"]) / cnt
            rhythm_pct = 100.0 * sum(n["tf"] for n in judged) / cnt
            for i, (lab, val) in enumerate(((tr("NOTEN"), notes_pct), (tr("RHYTHMUS"), rhythm_pct))):
                x = w - 20 - (1 - i) * 150
                col = GREEN if val >= 85 else YELLOW if val >= 60 else RED
                c.create_text(x, 22, anchor="e", text=lab, fill=MUTED, font=font_px(11, "bold"))
                c.create_text(x, 44, anchor="e", text=f"{val:.0f} %", fill=col, font=font_px(26, "bold"))
        elif not live:
            s = self.app.settings
            c.create_text(w - 20, 22, anchor="e", fill=MUTED, font=font_px(14),
                          text=tr("{n} Noten · {bpm} BPM · ca. {sec} s", n=len(run.notes), bpm=s["ex_bpm"],
                                  sec=f"{run.t_end - run.t0:.0f}"))
            c.create_text(w - 20, 44, anchor="e", fill=FG, font=font_px(14, "bold"), text=self.best_text)


    def draw_idle_overlay(self, w, h):
        c = self.canvas
        lines = []
        if self.result:
            self.draw_result(w, h)
            return
        if self.message:
            lines.append((self.message, FG))
        p = self.pattern()
        if p is not None and not self.message:
            lines.append((tr("Muster aus {file} · Stimmung: {tuning}", file=p["file"],
                             tuning=tuning_text(p["tuning"], self.app.settings["naming"])), ACCENT))
            bk = self.backing(p)
            if bk:
                names = ", ".join(b["name"] or "?" for b in bk)
                if self.band_on():
                    lines.append((tr("♫ Band spielt mit: {tracks}", tracks=names), GREEN))
                else:
                    lines.append((tr("♫ Band verfügbar ({tracks}) – mit „♫ Band“ oder B einschalten.",
                                     tracks=names), MUTED))
            elif "backing" not in p:
                lines.append((tr("Für den Band-Modus „{file}“ bitte erneut importieren.", file=p["file"]), MUTED))
        lines.append((tr("Start mit der Leertaste oder „▶ Start“ – nach 4 Vorzählern geht es los."), MUTED))
        if not self.app.settings.get("latency_calibrated") and self.app.settings["latency_ms"] == 0:
            lines.append((tr("Tipp: Einmal „Latenz kalibrieren“ für ein genaues Rhythmus-Scoring."), YELLOW))
        bw = min(760, w - 60)
        bh = 26 * len(lines) + 22
        x0, y0 = (w - bw) / 2, 110
        c.create_rectangle(x0, y0, x0 + bw, y0 + bh, fill=BG, outline=BORDER)
        y = y0 + 24
        for txt, col in lines:
            c.create_text(w / 2, y, text=txt, fill=col, font=font_px(14, "bold"), width=bw - 30)
            y += 26

    def draw_result(self, w, h):
        c = self.canvas
        summ, extra, record = self.result
        c.create_rectangle(0, 0, w, h, fill=BG, stipple="gray75", outline="")
        pw, ph = min(620, w - 40), min(400, h - 30)
        x0, y0 = (w - pw) / 2, (h - ph) / 2
        c.create_rectangle(x0, y0, x0 + pw, y0 + ph, fill=PANEL2, outline=BORDER, width=2)
        gcol = {"S": YELLOW, "A": GREEN, "B": "#9be15d", "C": ORANGE}.get(summ["grade"], RED)
        c.create_text(x0 + 90, y0 + 95, text=summ["grade"], fill=gcol, font=font_px(110, "bold"))
        c.create_text(x0 + 180, y0 + 50, anchor="w", text=tr("Ergebnis"), fill=MUTED, font=font_px(14, "bold"))
        c.create_text(x0 + 180, y0 + 84, anchor="w", text=tr("{score} Punkte", score=fmt_int(summ["score"])),
                      fill=FG, font=font_px(34, "bold"))
        if extra:
            c.create_text(x0 + 180, y0 + 122, anchor="w", text=extra,
                          fill=YELLOW if record else MUTED, font=font_px(14, "bold"))

        def bar(y, label, val):
            col = GREEN if val >= 85 else YELLOW if val >= 60 else RED
            c.create_text(x0 + 30, y, anchor="w", text=label, fill=FG, font=font_px(15, "bold"))
            bx0, bx1 = x0 + 170, x0 + pw - 100
            c.create_rectangle(bx0, y - 8, bx1, y + 8, fill=PANEL, outline="")
            c.create_rectangle(bx0, y - 8, bx0 + (bx1 - bx0) * val / 100.0, y + 8, fill=col, outline="")
            c.create_text(x0 + pw - 30, y, anchor="e", text=f"{val:.0f} %", fill=col, font=font_px(18, "bold"))

        bar(y0 + 180, tr("Noten getroffen"), summ["notes_pct"])
        bar(y0 + 220, tr("Rhythmus"), summ["rhythm_pct"])
        cnt = summ["counts"]
        parts = [f"{tr(k)}: {cnt[k]}" for k in ("Perfekt", "Gut", "OK", "zu früh", "zu spät",
                                             "falscher Ton", "Verpasst") if cnt.get(k)]
        c.create_text(x0 + 30, y0 + 265, anchor="w", text="   ".join(parts), fill=MUTED, font=font_px(13),
                      width=pw - 60)
        me = summ["mean_err_ms"]
        if me is not None:
            ms = f"{abs(me):.0f}"
            tend = tr("genau im Takt") if abs(me) < 8 else (tr("im Schnitt {ms} ms zu früh", ms=ms) if me < 0
                                                             else tr("im Schnitt {ms} ms zu spät", ms=ms))
            c.create_text(x0 + 30, y0 + 300, anchor="w", fill=FG, font=font_px(14),
                          text=tr("Timing: {tend}   ·   beste Serie: {best}", tend=tend, best=summ["best_streak"]))
        c.create_text(x0 + pw / 2, y0 + ph - 28, text=tr("Leertaste = nochmal"), fill=MUTED,
                      font=font_px(13, "bold"))


# ----------------------------------------------------------------------------------------------
# Optionen
# ----------------------------------------------------------------------------------------------
class OptionsView:
    def __init__(self, app, parent):
        self.app = app
        s = app.settings
        self.frame = ttk.Frame(parent)
        outer = ttk.Frame(self.frame)
        outer.pack(fill="both", expand=True, padx=16, pady=16)
        outer.columnconfigure(0, weight=1)
        outer.columnconfigure(1, weight=1)

        # ---- Audio ----
        audio = ttk.LabelFrame(outer, text=tr("Audio-Eingang"), padding=12)
        audio.grid(row=0, column=0, columnspan=2, sticky="nsew", pady=(0, 12))
        audio.columnconfigure(1, weight=1)

        ttk.Label(audio, text=tr("Treiber / API:")).grid(row=0, column=0, sticky="w", pady=4)
        self.api_var = tk.StringVar()
        self.api_cb = ttk.Combobox(audio, textvariable=self.api_var, state="readonly", width=30)
        self.api_cb.grid(row=0, column=1, sticky="w", pady=4, padx=8)
        self.api_cb.bind("<<ComboboxSelected>>", self.on_api)
        ttk.Button(audio, text=tr("Geräteliste aktualisieren"), command=self.rescan).grid(row=0, column=2, sticky="e")

        ttk.Label(audio, text=tr("Eingangsgerät:")).grid(row=1, column=0, sticky="w", pady=4)
        self.dev_var = tk.StringVar()
        self.dev_cb = ttk.Combobox(audio, textvariable=self.dev_var, state="readonly", width=60)
        self.dev_cb.grid(row=1, column=1, columnspan=2, sticky="ew", pady=4, padx=8)
        self.dev_cb.bind("<<ComboboxSelected>>", self.on_device)

        ttk.Label(audio, text=tr("Kanal:")).grid(row=2, column=0, sticky="w", pady=4)
        self.ch_var = tk.StringVar()
        self.ch_cb = ttk.Combobox(audio, textvariable=self.ch_var, state="readonly", width=12)
        self.ch_cb.grid(row=2, column=1, sticky="w", pady=4, padx=8)
        self.ch_cb.bind("<<ComboboxSelected>>", self.on_channel)

        ttk.Label(audio, text=tr("Pegel:")).grid(row=3, column=0, sticky="w", pady=4)
        lv = ttk.Frame(audio)
        lv.grid(row=3, column=1, columnspan=2, sticky="ew", padx=8)
        self.level = tk.Canvas(lv, width=320, height=16, bg=PANEL, highlightthickness=0)
        self.level.pack(side="left")
        self.live_lbl = tk.Label(lv, text="", bg=BG, fg=MUTED, font=("Segoe UI", 11, "bold"))
        self.live_lbl.pack(side="left", padx=12)

        ttk.Label(audio, text=tr("Empfindlichkeit\n(Rauschschwelle):")).grid(row=4, column=0, sticky="w", pady=4)
        gf = ttk.Frame(audio)
        gf.grid(row=4, column=1, columnspan=2, sticky="ew", padx=8)
        self.gate_var = tk.DoubleVar(value=s["gate_db"])
        ttk.Scale(gf, from_=-80, to=-20, variable=self.gate_var, length=320,
                  command=lambda v: self.on_gate()).pack(side="left")
        self.gate_lbl = ttk.Label(gf, text="", width=30, style="Muted.TLabel")
        self.gate_lbl.pack(side="left", padx=12)

        ttk.Label(audio, text=tr("Klick-Ausgabe\n(Fingerübungen):")).grid(row=5, column=0, sticky="w", pady=4)
        self.out_var = tk.StringVar()
        self.out_cb = ttk.Combobox(audio, textvariable=self.out_var, state="readonly", width=60)
        self.out_cb.grid(row=5, column=1, columnspan=2, sticky="ew", pady=4, padx=8)
        self.out_cb.bind("<<ComboboxSelected>>", self.on_output)

        self.status_lbl = tk.Label(audio, text="", bg=BG, fg=MUTED, font=("Segoe UI", 10), anchor="w",
                                   justify="left", wraplength=800)
        self.status_lbl.grid(row=6, column=0, columnspan=3, sticky="ew", pady=(6, 0))

        # ---- Trainer ----
        trf = ttk.LabelFrame(outer, text=tr("Notentrainer"), padding=12)
        trf.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        trf.columnconfigure(1, weight=1)

        self.range_values = []
        ttk.Label(trf, text=tr("Tiefster Ton:")).grid(row=0, column=0, sticky="w", pady=3)
        self.low_var = tk.StringVar()
        self.low_cb = ttk.Combobox(trf, textvariable=self.low_var, state="readonly", width=24)
        self.low_cb.grid(row=0, column=1, sticky="w", padx=8, pady=3)
        self.low_cb.bind("<<ComboboxSelected>>", self.on_range)
        ttk.Label(trf, text=tr("Höchster Ton:")).grid(row=1, column=0, sticky="w", pady=3)
        self.high_var = tk.StringVar()
        self.high_cb = ttk.Combobox(trf, textvariable=self.high_var, state="readonly", width=24)
        self.high_cb.grid(row=1, column=1, sticky="w", padx=8, pady=3)
        self.high_cb.bind("<<ComboboxSelected>>", self.on_range)

        ttk.Label(trf, text=tr("Vorzeichen:")).grid(row=2, column=0, sticky="nw", pady=3)
        self.acc_var = tk.StringVar(value=s["accidentals"])
        af = ttk.Frame(trf)
        af.grid(row=2, column=1, sticky="w", padx=8)
        for val, txt in (("none", tr("Nur Stammtöne")), ("sharp", "♯"), ("flat", "♭"), ("both", tr("♯ und ♭"))):
            ttk.Radiobutton(af, text=txt, value=val, variable=self.acc_var,
                            command=self.on_trainer_opt).pack(side="left", padx=(0, 10))

        ttk.Label(trf, text=tr("Anzeige:")).grid(row=3, column=0, sticky="nw", pady=3)
        self.disp_var = tk.StringVar(value=s["display"])
        df = ttk.Frame(trf)
        df.grid(row=3, column=1, sticky="w", padx=8)
        for val, txt in (("name", tr("Notenname")), ("staff", tr("Notenschrift")), ("both", tr("Beides"))):
            ttk.Radiobutton(df, text=txt, value=val, variable=self.disp_var,
                            command=self.on_trainer_opt).pack(side="left", padx=(0, 10))

        self.exact_var = tk.BooleanVar(value=s["exact_octave"])
        ttk.Checkbutton(trf, text=tr("Exakte Oktave muss getroffen werden"), variable=self.exact_var,
                        command=self.on_trainer_opt).grid(row=4, column=0, columnspan=2, sticky="w", pady=3)
        self.oct_var = tk.BooleanVar(value=s["show_octave"])
        ttk.Checkbutton(trf, text=tr("Oktavzahl beim Notennamen anzeigen"), variable=self.oct_var,
                        command=self.on_trainer_opt).grid(row=5, column=0, columnspan=2, sticky="w", pady=3)
        self.pos_var = tk.BooleanVar(value=s["show_positions"])
        ttk.Checkbutton(trf, text=tr("Griffpositionen als Hilfe anzeigen"), variable=self.pos_var,
                        command=self.on_trainer_opt).grid(row=6, column=0, columnspan=2, sticky="w", pady=3)

        ttk.Label(trf, text=tr("Schwere Noten\nbevorzugen:")).grid(row=7, column=0, sticky="nw", pady=(8, 3))
        self.focus_var = tk.StringVar(value=s["focus"])
        ff = ttk.Frame(trf)
        ff.grid(row=7, column=1, sticky="w", padx=8, pady=(8, 3))
        for val, txt in (("off", tr("Aus (reiner Zufall)")), ("normal", tr("Normal")), ("strong", tr("Stark"))):
            ttk.Radiobutton(ff, text=txt, value=val, variable=self.focus_var,
                            command=self.on_trainer_opt).pack(side="left", padx=(0, 10))

        # ---- Allgemein ----
        gen = ttk.LabelFrame(outer, text=tr("Allgemein"), padding=12)
        gen.grid(row=1, column=1, sticky="nsew", padx=(6, 0))
        ttk.Label(gen, text=tr("Sprache:") + ("" if LANG == "en" else "\n(Language)")).grid(
            row=0, column=0, sticky="nw", pady=(3, 12))
        self.lang_var = tk.StringVar(value=LANGUAGES.get(s["language"], LANGUAGES["de"]))
        lcb = ttk.Combobox(gen, textvariable=self.lang_var, values=list(LANGUAGES.values()), state="readonly",
                           width=16)
        lcb.grid(row=0, column=1, sticky="nw", padx=8, pady=(3, 12))
        lcb.bind("<<ComboboxSelected>>", self.on_language)

        ttk.Label(gen, text=tr("Notennamen:")).grid(row=1, column=0, sticky="nw", pady=3)
        self.naming_var = tk.StringVar(value=s["naming"])
        nf = ttk.Frame(gen)
        nf.grid(row=1, column=1, sticky="w", padx=8)
        ttk.Radiobutton(nf, text=tr("International (… A B C)"), value="international", variable=self.naming_var,
                        command=self.on_naming).pack(anchor="w")
        ttk.Radiobutton(nf, text=tr("Deutsch (… A H C, Fis, Es)"), value="deutsch", variable=self.naming_var,
                        command=self.on_naming).pack(anchor="w")

        ttk.Label(gen, text=tr("Kammerton A4:")).grid(row=2, column=0, sticky="w", pady=(12, 3))
        kf = ttk.Frame(gen)
        kf.grid(row=2, column=1, sticky="w", padx=8, pady=(12, 3))
        self.a4_var = tk.StringVar(value=f"{s['a4']:.0f}")
        sp = tk.Spinbox(kf, from_=415, to=466, increment=1, textvariable=self.a4_var, width=6,
                        command=self.on_a4, bg=PANEL, fg=FG, buttonbackground=PANEL2, insertbackground=FG,
                        relief="flat", font=("Segoe UI", 11))
        sp.pack(side="left")
        sp.bind("<FocusOut>", lambda e: self.on_a4())
        sp.bind("<Return>", lambda e: self.on_a4())
        ttk.Label(kf, text="Hz").pack(side="left", padx=6)

        ttk.Label(gen, text=tr("Erkennung"), foreground=ACCENT,
                  font=("Segoe UI", 10, "bold")).grid(row=3, column=0, columnspan=2, sticky="w", pady=(16, 2))
        ttk.Label(gen, text=tr("Toleranz:")).grid(row=4, column=0, sticky="w", pady=3)
        tf = ttk.Frame(gen)
        tf.grid(row=4, column=1, sticky="w", padx=8)
        self.tol_var = tk.DoubleVar(value=s["tolerance"])
        ttk.Scale(tf, from_=10, to=50, variable=self.tol_var, length=180,
                  command=lambda v: self.on_trainer_opt()).pack(side="left")
        self.tol_lbl = ttk.Label(tf, text="", style="Muted.TLabel", width=10)
        self.tol_lbl.pack(side="left", padx=8)

        ttk.Label(gen, text=tr("Haltezeit:")).grid(row=5, column=0, sticky="w", pady=3)
        hf = ttk.Frame(gen)
        hf.grid(row=5, column=1, sticky="w", padx=8)
        self.hold_var = tk.DoubleVar(value=s["hold_ms"])
        ttk.Scale(hf, from_=50, to=800, variable=self.hold_var, length=180,
                  command=lambda v: self.on_trainer_opt()).pack(side="left")
        self.hold_lbl = ttk.Label(hf, text="", style="Muted.TLabel", width=10)
        self.hold_lbl.pack(side="left", padx=8)

        ttk.Label(gen, text=tr("Toleranz = wie genau die Note gestimmt sein muss.\n"
                               "Haltezeit = wie lange der Ton stabil klingen muss.\n"
                               "Einstellungen werden automatisch gespeichert."),
                  style="Muted.TLabel", justify="left").grid(row=6, column=0, columnspan=2, sticky="w", pady=(14, 0))

        self.fill_range_values()
        self.update_labels()
        self.devices = {}
        self.populate_devices()

    # --- Audio -------------------------------------------------------------------------------
    def populate_devices(self):
        s = self.app.settings
        self.devices = list_input_devices()
        apis = list(self.devices)
        self.api_cb.configure(values=apis)
        idx = self.app.current_device_index()
        if idx is None:
            self.set_status(tr("Kein Audio-Eingang gefunden. Bitte Mikrofon / Interface anschließen und "
                               "„Geräteliste aktualisieren“ klicken."), RED)
            return
        api_name = sd.query_hostapis(sd.query_devices(idx)["hostapi"])["name"]
        self.api_var.set(api_name)
        self.fill_devices(api_name, select_index=idx)
        self.fill_outputs()

    def fill_outputs(self):
        api_name = self.app.settings.get("hostapi") or self.api_var.get()
        names = [n for _i, n in list_output_devices(api_name)]
        self.out_cb.configure(values=[tr("Standard")] + names)
        cur = self.app.settings.get("out_device") or ""
        self.out_var.set(cur if cur in names else tr("Standard"))

    def on_output(self, _e=None):
        v = self.out_var.get()
        self.app.settings["out_device"] = "" if v == tr("Standard") else v
        self.app.save()

    def fill_devices(self, api_name, select_index=None):
        devs = self.devices.get(api_name, [])
        self.dev_cb.configure(values=[d[1] for d in devs])
        chosen = None
        for d in devs:
            if d[0] == select_index:
                chosen = d
        if chosen is None and devs:
            api_info = [a for a in sd.query_hostapis() if a["name"] == api_name]
            default = api_info[0]["default_input_device"] if api_info else -1
            chosen = next((d for d in devs if d[0] == default), devs[0])
        if chosen:
            self.dev_var.set(chosen[1])
            self.fill_channels(chosen)
        return chosen

    def fill_channels(self, dev):
        n = dev[2]
        self.ch_cb.configure(values=[tr("Kanal {n}", n=i + 1) for i in range(n)])
        ch = min(int(self.app.settings["channel"]), n - 1)
        self.ch_var.set(tr("Kanal {n}", n=ch + 1))

    def selected_device(self):
        for d in self.devices.get(self.api_var.get(), []):
            if d[1] == self.dev_var.get():
                return d
        return None

    def on_api(self, _e=None):
        self.app.settings["channel"] = 0
        dev = self.fill_devices(self.api_var.get())
        if dev:
            self.apply_device(dev)

    def on_device(self, _e=None):
        dev = self.selected_device()
        if dev:
            self.app.settings["channel"] = 0
            self.fill_channels(dev)
            self.apply_device(dev)

    def on_channel(self, _e=None):
        dev = self.selected_device()
        if dev:
            self.app.settings["channel"] = int(self.ch_var.get().split()[-1]) - 1
            self.apply_device(dev)

    def apply_device(self, dev):
        s = self.app.settings
        s["hostapi"] = self.api_var.get()
        s["device"] = dev[1]
        self.app.save()
        self.app.start_audio(dev[0])
        self.fill_outputs()

    def rescan(self):
        self.app.engine.stop()
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass
        self.populate_devices()
        idx = self.app.current_device_index()
        if idx is not None:
            self.app.start_audio(idx)

    def set_status(self, text, color=MUTED):
        self.status_lbl.configure(text=text, fg=color)

    def on_gate(self):
        self.app.settings["gate_db"] = round(self.gate_var.get(), 1)
        self.update_labels()
        self.app.save_later()

    def update_level(self, db, freq):
        c = self.level
        c.delete("all")
        w, h = int(c["width"]), int(c["height"])
        gate_db = self.app.settings["gate_db"]
        frac = max(0.0, min(1.0, (db + 80.0) / 80.0))
        col = GREEN if db >= gate_db else MUTED
        if db > -6:
            col = RED
        c.create_rectangle(0, 0, w * frac, h, fill=col, outline="")
        gx = w * max(0.0, min(1.0, (gate_db + 80.0) / 80.0))
        c.create_line(gx, 0, gx, h, fill=YELLOW, width=2)
        if freq:
            n = int(round(freq_to_midi(freq, self.app.settings["a4"])))
            self.live_lbl.configure(text=f"{full_name(n, self.app.settings['naming'])}  ({freq:.1f} Hz)", fg=GREEN)
        else:
            self.live_lbl.configure(text=f"{db:.0f} dB" if db > -120 else "", fg=MUTED)

    # --- Trainer -----------------------------------------------------------------------------
    def fill_range_values(self):
        s = self.app.settings
        tuning = TUNINGS["Standard (E A D G B E)"]
        vals = []
        for m in range(MIDI_MIN, MIDI_MAX + 1):
            label = full_name(m, s["naming"])
            if m in tuning:
                label = tr("   (leere {n}. Saite)", _prefix=label, n=6 - tuning.index(m))
            elif m == 64 + 12:
                label = tr("   (12. Bund, hohe E-Saite)", _prefix=label)
            elif m == 88:
                label = tr("   (24. Bund, hohe E-Saite)", _prefix=label)
            vals.append(label)
        self.range_values = vals
        self.low_cb.configure(values=vals)
        self.high_cb.configure(values=vals)
        self.low_var.set(vals[int(s["low"]) - MIDI_MIN])
        self.high_var.set(vals[int(s["high"]) - MIDI_MIN])

    def on_range(self, _e=None):
        s = self.app.settings
        lo = self.range_values.index(self.low_var.get()) + MIDI_MIN
        hi = self.range_values.index(self.high_var.get()) + MIDI_MIN
        if lo > hi:
            lo, hi = hi, lo
        s["low"], s["high"] = lo, hi
        self.fill_range_values()
        self.app.save()
        self.app.trainer.settings_changed()

    def on_trainer_opt(self):
        s = self.app.settings
        s["accidentals"] = self.acc_var.get()
        s["display"] = self.disp_var.get()
        s["exact_octave"] = bool(self.exact_var.get())
        s["show_octave"] = bool(self.oct_var.get())
        s["show_positions"] = bool(self.pos_var.get())
        s["focus"] = self.focus_var.get()
        s["tolerance"] = int(round(self.tol_var.get()))
        s["hold_ms"] = int(round(self.hold_var.get() / 10.0) * 10)
        self.update_labels()
        self.app.save_later()
        self.app.trainer.settings_changed()

    def on_naming(self):
        self.app.settings["naming"] = self.naming_var.get()
        self.fill_range_values()
        self.app.save()
        self.app.trainer.redraw()
        self.app.tuner.build_strings()

    def on_language(self, _e=None):
        lang = next((k for k, v in LANGUAGES.items() if v == self.lang_var.get()), "de")
        if lang != self.app.settings["language"]:
            self.app.settings["language"] = lang
            self.app.save()
            self.app.root.after_idle(self.app.change_language)

    def on_a4(self):
        try:
            v = float(self.a4_var.get().replace(",", "."))
        except ValueError:
            v = self.app.settings["a4"]
        v = max(400.0, min(480.0, v))
        self.a4_var.set(f"{v:.0f}")
        self.app.settings["a4"] = v
        self.app.save()

    def update_labels(self):
        s = self.app.settings
        self.gate_lbl.configure(text=tr("{db} dB  (gelbe Linie im Pegel)", db=f"{s['gate_db']:.0f}"))
        self.tol_lbl.configure(text=tr("± {n} Cent", n=s["tolerance"]))
        self.hold_lbl.configure(text=f"{s['hold_ms']} ms")


# ----------------------------------------------------------------------------------------------
# Hauptanwendung
# ----------------------------------------------------------------------------------------------
class App:
    TICK_MS = 25

    def __init__(self):
        self.settings = load_settings()
        set_language(self.settings["language"])
        self.history = NoteHistory()
        self.engine = AudioEngine()
        self._save_job = None

        self.root = tk.Tk()
        self.root.title(tr(APP_NAME))
        self.root.configure(bg=BG)
        self.root.minsize(900, 620)
        self.root.geometry("1100x780")
        self.setup_style()
        base = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))
        try:
            self.root.iconbitmap(os.path.join(base, "icon.ico"))
        except Exception:
            pass

        self.build_ui()
        self.nb.select(self.tuner.frame)  # Start im Stimmgerät

        self.root.bind("<space>", self.on_space)
        self.root.bind("<KeyPress-p>", self.on_pause_key)
        self.root.bind("<KeyPress-P>", self.on_pause_key)
        self.root.bind("<KeyPress-b>", self.on_band_key)
        self.root.bind("<KeyPress-B>", self.on_band_key)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        self.level_db = -120.0
        idx = self.current_device_index()
        if idx is not None:
            self.start_audio(idx)

        self.root.after(50, self.dark_titlebar)
        self.root.after(self.TICK_MS, self.tick)

    # --- Setup -------------------------------------------------------------------------------
    def build_ui(self):
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True)
        self.trainer = TrainerView(self, self.nb)
        self.exercise = ExerciseView(self, self.nb)
        self.tuner = TunerView(self, self.nb)
        self.stats = StatsView(self, self.nb)
        self.options = OptionsView(self, self.nb)
        for view, title in ((self.tuner, "Stimmgerät"), (self.trainer, "Notentrainer"),
                            (self.exercise, "Fingerübungen"), (self.stats, "Statistik"), (self.options, "Optionen")):
            self.nb.add(view.frame, text=f"  {tr(title)}  ")
        self.nb.bind("<<NotebookTabChanged>>", self.on_tab_changed)

    def change_language(self):
        """Baut die Oberfläche in der neuen Sprache neu auf (Audio läuft weiter, Sitzungswerte bleiben)."""
        set_language(self.settings["language"])
        self.exercise.stop(aborted=True)
        old = self.trainer
        keep = {k: getattr(old, k) for k in ("correct", "skipped", "streak", "best_streak", "times")}
        target = old.target
        self.root.title(tr(APP_NAME))
        self.nb.destroy()
        self.build_ui()
        t = self.trainer
        for k, v in keep.items():
            setattr(t, k, v)
        if target is not None and target[0] in t.pool():
            t.target = target
        t.update_stats()
        self.nb.select(self.options.frame)
        if self.engine.running and self.engine.device_index is not None:
            self.show_audio_status(self.engine.device_index)
        else:
            idx = self.current_device_index()
            if idx is not None:
                self.start_audio(idx)

    def setup_style(self):
        st = ttk.Style(self.root)
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL, bordercolor=BORDER,
                     lightcolor=PANEL, darkcolor=PANEL, troughcolor=PANEL, focuscolor=BG,
                     selectbackground=ACCENT, selectforeground="white", font=("Segoe UI", 10),
                     insertcolor=FG)
        st.configure("TFrame", background=BG)
        st.configure("TLabel", background=BG, foreground=FG)
        st.configure("Muted.TLabel", background=BG, foreground=MUTED)
        st.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(8, 8, 8, 0))
        st.configure("TNotebook.Tab", background=PANEL, foreground=MUTED, padding=(18, 8),
                     font=("Segoe UI", 11), borderwidth=0)
        st.map("TNotebook.Tab", background=[("selected", ACCENT)], foreground=[("selected", "white")])
        st.configure("TButton", background=PANEL2, foreground=FG, padding=(14, 7), borderwidth=0)
        st.map("TButton", background=[("pressed", ACCENT), ("active", "#3c414b")])
        st.configure("Accent.TButton", background=ACCENT, foreground="white")
        st.map("Accent.TButton", background=[("pressed", "#3a6fd8"), ("active", "#6a9dff")])
        st.configure("TLabelframe", background=BG, bordercolor=BORDER)
        st.configure("TLabelframe.Label", background=BG, foreground=ACCENT, font=("Segoe UI", 11, "bold"))
        st.configure("TCombobox", fieldbackground=PANEL, background=PANEL2, foreground=FG, arrowcolor=FG,
                     padding=4)
        st.map("TCombobox", fieldbackground=[("readonly", PANEL)], foreground=[("readonly", FG)],
               selectbackground=[("readonly", PANEL)], selectforeground=[("readonly", FG)])
        for w in ("TCheckbutton", "TRadiobutton"):
            st.configure(w, background=BG, foreground=FG, indicatorbackground=PANEL, indicatorforeground=FG,
                         upperbordercolor=BORDER, lowerbordercolor=BORDER)
            st.map(w, background=[("active", BG)], indicatorbackground=[("selected", ACCENT)],
                   indicatorforeground=[("selected", "white")])
        st.configure("Horizontal.TScale", background=ACCENT, troughcolor=PANEL, bordercolor=BORDER)
        self.root.option_add("*TCombobox*Listbox.background", PANEL)
        self.root.option_add("*TCombobox*Listbox.foreground", FG)
        self.root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.root.option_add("*TCombobox*Listbox.selectForeground", "white")
        self.root.option_add("*TCombobox*Listbox.font", ("Segoe UI", 10))

    def dark_titlebar(self):
        try:
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            val = ctypes.c_int(1)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(val), ctypes.sizeof(val))
            self.root.withdraw()
            self.root.deiconify()
        except Exception:
            pass

    # --- Audio -------------------------------------------------------------------------------
    def current_device_index(self):
        s = self.settings
        if s.get("device"):
            apis = sd.query_hostapis()
            for i, d in enumerate(sd.query_devices()):
                if (d["max_input_channels"] > 0 and d["name"] == s["device"]
                        and apis[d["hostapi"]]["name"] == s.get("hostapi")):
                    return i
        return default_input_device()

    def start_audio(self, idx):
        try:
            self.engine.start(idx, int(self.settings["channel"]))
            self.show_audio_status(idx)
        except Exception as e:  # noqa: BLE001
            self.engine.stop()
            if hasattr(self, "options"):
                self.options.set_status(tr("✗ Gerät konnte nicht geöffnet werden: {err}\nTipp: anderen Treiber "
                                           "(z. B. MME) oder anderes Gerät wählen. Unter Windows-Einstellungen › "
                                           "Datenschutz › Mikrofon den Zugriff für Desktop-Apps erlauben.", err=e), RED)

    def show_audio_status(self, idx):
        if not hasattr(self, "options"):
            return
        info = sd.query_devices(idx)
        api = sd.query_hostapis(info["hostapi"])["name"]
        self.options.set_status(tr("✓ Aktiv: {name}  ·  {api}  ·  Kanal {ch}  ·  {sr} Hz", name=info["name"], api=api,
                                   ch=self.engine.channel + 1, sr=self.engine.sr), GREEN)

    # --- Einstellungen -----------------------------------------------------------------------
    def save(self):
        save_settings(self.settings)

    def save_later(self):
        if self._save_job:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(600, self.save)

    # --- Tastatur ----------------------------------------------------------------------------
    def on_tab_is(self, view):
        return self.nb.select() == str(view.frame)

    def on_tab_changed(self, _e=None):
        if self.on_tab_is(self.stats):
            self.stats.redraw()
        if not self.on_tab_is(self.exercise) and self.exercise.run is not None:
            self.exercise.stop(aborted=True)

    def on_space(self, _e):
        if self.on_tab_is(self.trainer):
            self.trainer.skip()
            return "break"
        if self.on_tab_is(self.exercise):
            self.exercise.toggle()
            return "break"

    def on_pause_key(self, _e):
        if self.on_tab_is(self.trainer):
            self.trainer.toggle_pause()

    def on_band_key(self, _e):
        if self.on_tab_is(self.exercise):
            self.exercise.toggle_band()
            return "break"

    # --- Hauptschleife -----------------------------------------------------------------------
    def tick(self):
        now = time.monotonic()
        freq = None
        db = -120.0
        if self.engine.running:
            x = self.engine.latest()
            rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
            db = 20.0 * math.log10(rms + 1e-9)
            if db >= self.settings["gate_db"] and not self.on_tab_is(self.exercise):
                f, conf = detect_pitch(x, self.engine.sr)
                if f is not None and FREQ_MIN <= f <= FREQ_MAX:
                    freq = f
        self.level_db = db

        try:
            if self.on_tab_is(self.trainer):
                self.trainer.update(freq, db, now)
            elif self.on_tab_is(self.exercise):
                self.exercise.update(db)
            elif self.on_tab_is(self.tuner):
                self.tuner.update(freq, db, now)
            elif self.on_tab_is(self.options):
                self.options.update_level(db, freq)
        except Exception:
            import traceback
            traceback.print_exc()
        self.root.after(self.TICK_MS, self.tick)

    def on_close(self):
        self.exercise.stop(aborted=True)
        self.save()
        self.engine.stop()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    App().run()


if __name__ == "__main__":
    main()
