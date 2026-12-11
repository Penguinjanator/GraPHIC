#!/usr/bin/env python3
"""
Generate the official 1920x1080 @ 30fps GraPHIC Cinema Launch Trailer (v5, narrative cut, long-hold reading pace)
with procedural 120 BPM Hans-Zimmer/sci-fi stereo soundtrack, true optical
bloom, anamorphic lens flares, billboard-scale readable typography, and
100% authentic GPU simulation footage & 3D volumetric renders.

Usage:
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
        modern/scripts/make_graphic_hype_video.py

    # Render only QA keyframes (fast ~5s visual check):
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
        modern/scripts/make_graphic_hype_video.py --qa-only
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from scipy.io import wavfile
from scipy.signal import butter, lfilter

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "out"
OUT_VIDEO = OUT_DIR / "GraPHIC_hype_video.mp4"
OUT_AUDIO = OUT_DIR / "hype_soundtrack_tmp.wav"

W, H = 1920, 1080
FPS = 30
DURATION = 176.0  # Exact 88 bars @ 120 BPM (2.0s/bar, 0.5s/beat)
N_FRAMES = int(round(DURATION * FPS))
SR = 48000

# ---------------------------------------------------------------------------
# Cinema Color Palette (Pure Deep Space Obsidian + High-Contrast Luminous Ink)
# ---------------------------------------------------------------------------
BG_DARK = (3, 6, 13)
CYAN = (56, 200, 255)
CYAN_BRIGHT = (160, 234, 255)
AMBER = (255, 178, 36)
AMBER_BRIGHT = (255, 224, 128)
EMERALD = (45, 226, 166)
CORAL = (255, 92, 92)
VIOLET = (176, 140, 255)
WHITE = (248, 251, 255)
LIGHT = (212, 224, 240)   # High-legibility secondary copy (never dim gray!)
SUBTLE = (165, 182, 204)

# macOS verified font paths & indices
FONT_AVENIR = "/System/Library/Fonts/Avenir Next.ttc"
FONT_COND = "/System/Library/Fonts/Avenir Next Condensed.ttc"
FONT_MONO = "/System/Library/Fonts/Menlo.ttc"

# ---------------------------------------------------------------------------
# Narrative scene map (story spine)
#   Problem -> GraPHIC -> Ch.1 "the engine is fast & general"
#   -> pivot "fast enough to invent" -> Ch.2 SIMULATE -> LEARN -> DISCOVER -> VERIFY
#   -> recap + call to action.  Every boundary sits on a 2 s bar line.
# ---------------------------------------------------------------------------
SCENES = [
    (0.0, 8.0, "cold"),
    (8.0, 14.0, "title"),
    (14.0, 24.0, "speed"),
    (24.0, 36.0, "families"),
    (36.0, 44.0, "pivot"),
    (44.0, 50.0, "simulate"),
    (50.0, 58.0, "learn"),
    (58.0, 64.0, "discover"),
    (64.0, 72.0, "verify"),
    (72.0, 78.0, "outro"),
]
STEP_TIMES = [44.0, 50.0, 58.0, 64.0, 72.0]  # SIMULATE, LEARN, DISCOVER, VERIFY, (end)  [scene clock]

# Output TIMELINE.  Scene renderers are authored on the compact "scene clock" above (SCENES);
# each output segment maps video time -> scene clock with piecewise-linear knots.  Entrances
# play 1:1 (punchy), while the HOLD portions where text is fully on screen are stretched so
# every line stays up long enough to read.  Every segment boundary sits on a 2 s bar line.
TIMELINE = [
    # cold: problem setup (4.5 s) | 60,000 core-hours (6.5 s) | NOT ANYMORE (5 s)
    (0.0, 16.0, "cold", [(0.0, 0.0), (1.5, 1.45), (4.25, 2.25), (4.5, 2.5), (6.5, 4.5), (10.72, 5.22),
                         (11.0, 5.5), (11.9, 6.4), (15.7, 7.7), (16.0, 8.0)]),
    (16.0, 26.0, "title", [(16.0, 8.0), (19.0, 11.0), (25.55, 13.55), (26.0, 14.0)]),
    # three engine-speed stats, 6 s each
    (26.0, 44.0, "speed", [(26.0, 14.0), (27.1, 15.1), (31.6, 16.95), (32.0, 17.35),
                           (33.1, 18.45), (37.6, 20.3), (38.0, 20.7),
                           (39.1, 21.8), (43.55, 23.55), (44.0, 24.0)]),
    # six thruster families, 5 s each
    (44.0, 74.0, "families", [(44.0, 24.0)] + [kn for k in range(6) for kn in (
        (44.6 + 5 * k, 24.6 + 2 * k), (48.7 + 5 * k, 25.7 + 2 * k), (49.0 + 5 * k, 26.0 + 2 * k))]),
    # the question (7.5 s) | 4-step loop + case study (10.5 s)
    (74.0, 92.0, "pivot", [(74.0, 36.0), (76.3, 38.3), (81.15, 39.25), (81.5, 39.6), (83.7, 41.8),
                           (90.75, 42.85), (92.0, 44.0)]),
    (92.0, 104.0, "simulate", [(92.0, 44.0), (93.8, 45.8), (103.1, 49.1), (104.0, 50.0)]),
    # learn diagram (9.5 s) | accuracy & speed cards (8.5 s)
    (104.0, 122.0, "learn", [(104.0, 50.0), (107.2, 53.2), (113.15, 54.05), (113.5, 54.4), (115.8, 56.7),
                             (121.65, 57.65), (122.0, 58.0)]),
    # 8,192-design sweep + finalists (8 s) | moment of truth (6 s)
    (122.0, 136.0, "discover", [(122.0, 58.0), (122.3, 58.3), (126.3, 60.6), (126.9, 61.2), (129.7, 61.9),
                                (130.0, 62.2), (131.2, 63.19), (135.6, 63.784), (136.0, 64.0)]),
    # record verdict (10.5 s) | throttle range (7.5 s)
    (136.0, 154.0, "verify", [(136.0, 64.0), (138.6, 66.6), (146.15, 67.65), (146.5, 68.0), (148.6, 70.1),
                              (153.55, 71.55), (154.0, 72.0)]),
    (154.0, 164.0, "scorecard", [(154.0, 100.0), (156.4, 102.4), (163.6, 105.6), (164.0, 106.0)]),
    (164.0, 176.0, "outro", [(164.0, 72.0), (166.1, 74.1), (175.2, 77.15), (176.0, 78.0)]),
]
PIPE_STEPS = [("SIMULATE", AMBER), ("LEARN", EMERALD), ("DISCOVER", VIOLET), ("VERIFY", CYAN)]
PIPE_DESC = [
    ("True physics on", "thousands of designs"),
    ("AI learns to predict", "what physics will do"),
    ("AI searches 8,192", "brand-new designs"),
    ("Best picks re-run in", "true physics, blind"),
]
HUD_CY, HUD_SCALE = 64, 1.0
LEARN_CARD_W, LEARN_CARD_H = 400, 270
LEARN_CARDS = [(110, 250), (140, 280), (170, 310)]
DISC_ROWS, DISC_COLS, DISC_CELL = 64, 128, 10  # 8,192 candidate designs
DISC_X0, DISC_Y0 = (W - DISC_COLS * DISC_CELL) // 2, 220


# ---------------------------------------------------------------------------
# Easing & Math Helpers
# ---------------------------------------------------------------------------
def clamp01(x: float) -> float:
    return 0.0 if x <= 0.0 else (1.0 if x >= 1.0 else x)


def ease_out_cubic(x: float) -> float:
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 3


def ease_out_quint(x: float) -> float:
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 5


def ease_out_back(x: float, s: float = 1.15) -> float:
    x = clamp01(x)
    u = x - 1.0
    return 1.0 + (s + 1.0) * (u ** 3) + s * (u ** 2)


def ease_in_out_cubic(x: float) -> float:
    x = clamp01(x)
    return 4.0 * x * x * x if x < 0.5 else 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def seg_p(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t0 else 0.0
    return clamp01((t - t0) / (t1 - t0))


def lerp(a: float, b: float, u: float) -> float:
    return a + (b - a) * u


# ---------------------------------------------------------------------------
# Procedural 120 BPM Cinema Trailer Score (48 kHz Stereo — 64.0s / 32 Bars)
# ---------------------------------------------------------------------------
def midi_to_hz(note: float) -> float:
    return 440.0 * (2.0 ** ((note - 69.0) / 12.0))


def lp_filter(sig: np.ndarray, cutoff_hz: float, sr: int = SR, order: int = 3) -> np.ndarray:
    nyq = 0.5 * sr
    wn = min(0.95, max(0.001, cutoff_hz / nyq))
    b, a = butter(order, wn, btype="low")
    return lfilter(b, a, sig)


def bp_filter(sig: np.ndarray, lo_hz: float, hi_hz: float, sr: int = SR, order: int = 2) -> np.ndarray:
    nyq = 0.5 * sr
    lo = min(0.92, max(0.002, lo_hz / nyq))
    hi = min(0.96, max(lo + 0.01, hi_hz / nyq))
    b, a = butter(order, [lo, hi], btype="band")
    return lfilter(b, a, sig)


def add_stereo(buf_l: np.ndarray, buf_r: np.ndarray, sig_l: np.ndarray, sig_r: np.ndarray, start_s: float) -> None:
    i0 = int(round(start_s * SR))
    if i0 >= len(buf_l):
        return
    if i0 < 0:
        sig_l = sig_l[-i0:]
        sig_r = sig_r[-i0:]
        i0 = 0
    n = min(len(sig_l), len(buf_l) - i0)
    if n <= 0:
        return
    buf_l[i0 : i0 + n] += sig_l[:n]
    buf_r[i0 : i0 + n] += sig_r[:n]


def synth_kick(gain: float = 0.78) -> np.ndarray:
    dur = 0.36
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    freq = 38.0 + 128.0 * np.exp(-t * 38.0)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t * 9.0)
    click = np.sin(2.0 * np.pi * 1950.0 * t) * np.exp(-t * 155.0) * 0.30
    return gain * np.tanh((body + click) * 1.55)


def synth_snare(rng: np.random.Generator, gain: float = 0.42) -> np.ndarray:
    dur = 0.28
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    noise = bp_filter(rng.standard_normal(len(t)), 950.0, 8200.0) * np.exp(-t * 15.0)
    tone = np.sin(2.0 * np.pi * (175.0 + 95.0 * np.exp(-t * 42.0)) * t) * np.exp(-t * 20.0) * 0.55
    return gain * np.tanh((noise * 1.15 + tone) * 1.35)


def synth_tick(rng: np.random.Generator, gain: float = 0.22) -> np.ndarray:
    dur = 0.055
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    ping = np.sin(2.0 * np.pi * 2400.0 * t) * np.exp(-t * 95.0)
    noise = bp_filter(rng.standard_normal(len(t)), 3500.0, 11000.0) * np.exp(-t * 110.0) * 0.7
    return gain * (ping + noise)


def synth_hat(rng: np.random.Generator, gain: float = 0.11, open_hat: bool = False) -> np.ndarray:
    dur = 0.20 if open_hat else 0.06
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    noise = bp_filter(rng.standard_normal(len(t)), 6800.0, 16000.0)
    decay = 14.0 if open_hat else 62.0
    return gain * noise * np.exp(-t * decay)


def synth_braaam(root_midi: float = 38.0, dur: float = 2.4, gain: float = 0.48) -> tuple[np.ndarray, np.ndarray]:
    """Hans Zimmer-style detuned analog brass cinema BRAAAM."""
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    f0 = midi_to_hz(root_midi)
    l = np.zeros(n)
    r = np.zeros(n)
    # Thick detuned sawtooth stack across root + octave
    for det_idx, det in enumerate([-0.008, -0.003, 0.0, 0.0035, 0.0085]):
        f = f0 * (1.0 + det)
        w = np.zeros(n)
        for k in range(1, 11):
            w += (1.0 / k) * np.sin(2.0 * np.pi * k * f * t + det_idx * 0.6)
        if det_idx % 2 == 0:
            l += w
            r += w * 0.75
        else:
            r += w
            l += w * 0.75
    # Sub sine reinforcement
    sub = np.sin(2.0 * np.pi * f0 * t) * 1.4
    l = lp_filter(l * 0.28 + sub, 520.0)
    r = lp_filter(r * 0.28 + sub, 560.0)
    env = np.minimum(1.0, t / 0.07) * np.exp(-t * 1.05) * np.minimum(1.0, (dur - t) / 0.25)
    return gain * np.tanh(l * 1.6) * env, gain * np.tanh(r * 1.6) * env


def synth_impact(rng: np.random.Generator, gain: float = 0.90, pitch_lo: float = 32.0) -> tuple[np.ndarray, np.ndarray]:
    dur = 1.9
    t = np.linspace(0.0, dur, int(SR * dur), endpoint=False)
    freq = pitch_lo + 96.0 * np.exp(-t * 7.2)
    phase = 2.0 * np.pi * np.cumsum(freq) / SR
    sub = np.sin(phase) * np.exp(-t * 1.9)
    n1 = lp_filter(rng.standard_normal(len(t)), 1050.0) * np.exp(-t * 4.0) * 0.50
    n2 = lp_filter(rng.standard_normal(len(t)), 1250.0) * np.exp(-t * 3.8) * 0.50
    return gain * np.tanh((sub + n1) * 1.45), gain * np.tanh((sub + n2) * 1.45)


def synth_riser(rng: np.random.Generator, dur: float = 2.0, gain: float = 0.40) -> tuple[np.ndarray, np.ndarray]:
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    u = t / dur
    env = (u ** 2.3) * np.minimum(1.0, (1.0 - u) * 32.0)
    freq = 146.8 * (2.0 ** (2.3 * (u ** 1.65)))
    ph = 2.0 * np.pi * np.cumsum(freq) / SR
    shimmer = (np.sin(ph) + 0.55 * np.sin(2.0 * ph + 0.5)) * 0.42
    nl = bp_filter(rng.standard_normal(n), 380.0, 5200.0) * 0.85
    nr = bp_filter(rng.standard_normal(n), 460.0, 6000.0) * 0.85
    return gain * env * (shimmer + nl), gain * env * (shimmer + nr)


def synth_arp_note(midi: float, dur: float, cutoff: float, gain: float = 0.16) -> np.ndarray:
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    f = midi_to_hz(midi)
    sig = np.zeros(n)
    for k in range(1, 7):
        sig += ((-1) ** (k + 1)) * (1.0 / k) * (
            np.sin(2.0 * np.pi * k * f * 0.9965 * t)
            + np.sin(2.0 * np.pi * k * f * 1.0035 * t)
        )
    sig = lp_filter(sig * 0.42, cutoff)
    attack = np.minimum(1.0, t / 0.006)
    decay = np.exp(-t * 7.0)
    return gain * sig * attack * decay


def synth_lead_note(midi: float, dur: float, gain: float = 0.16) -> tuple[np.ndarray, np.ndarray]:
    """Soaring stereo supersaw lead melody for climax."""
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    f = midi_to_hz(midi)
    vib = 1.0 + 0.0025 * np.sin(2.0 * np.pi * 5.2 * t)
    ph1 = 2.0 * np.pi * np.cumsum(f * 0.996 * vib) / SR
    ph2 = 2.0 * np.pi * np.cumsum(f * 1.004 * vib) / SR
    w1 = np.sin(ph1) + 0.5 * np.sin(2 * ph1) + 0.3 * np.sin(3 * ph1) + 0.18 * np.sin(4 * ph1)
    w2 = np.sin(ph2) + 0.5 * np.sin(2 * ph2) + 0.3 * np.sin(3 * ph2) + 0.18 * np.sin(4 * ph2)
    l = lp_filter(w1 * 0.45, 3200.0)
    r = lp_filter(w2 * 0.45, 3400.0)
    env = np.minimum(1.0, t / 0.03) * np.minimum(1.0, (dur - t) / 0.18) * np.exp(-t * 0.85)
    return gain * l * env, gain * r * env


def synth_pad_chord(midis: list[float], dur: float, cutoff: float, gain: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    n = int(SR * dur)
    t = np.linspace(0.0, dur, n, endpoint=False)
    l = np.zeros(n)
    r = np.zeros(n)
    for idx, m in enumerate(midis):
        f = midi_to_hz(m)
        det = 1.0 + (idx - 1.5) * 0.0024
        w1 = np.sin(2.0 * np.pi * f * det * t) + 0.45 * np.sin(2.0 * np.pi * 2.0 * f * det * t) + 0.22 * np.sin(2.0 * np.pi * 3.0 * f * det * t)
        w2 = np.sin(2.0 * np.pi * f * (2.0 - det) * t + 0.7) + 0.45 * np.sin(2.0 * np.pi * 2.0 * f * (2.0 - det) * t + 0.5)
        l += w1
        r += w2
    l = lp_filter(l / max(1, len(midis)), cutoff)
    r = lp_filter(r / max(1, len(midis)), cutoff)
    env = np.minimum(1.0, t / 0.30) * np.minimum(1.0, (dur - t) / 0.45)
    return gain * l * env, gain * r * env


def generate_soundtrack(out_wav: Path) -> None:
    """88-bar (176.0s) 120 BPM score aligned to the narrative TIMELINE (2 s bars)."""
    rng = np.random.default_rng(77)
    n_tot = int(SR * DURATION)
    buf_l = np.zeros(n_tot, dtype=np.float64)
    buf_r = np.zeros(n_tot, dtype=np.float64)

    beat = 0.50
    bar = 2.00
    n_bars = int(round(DURATION / bar))

    # Epic D-minor progression: Dm -> Bb -> F -> C
    prog = [
        ([38, 50, 57, 62, 65], 38),  # Dm
        ([34, 46, 53, 58, 62], 34),  # Bb
        ([41, 53, 57, 60, 65], 41),  # F
        ([36, 48, 55, 60, 64], 36),  # C
    ]

    # Bar map:  0-7 cold open | 8-12 title | 13-21 engine speed | 22-36 six families (high energy)
    #           37-39 pivot (quiet question) | 40-45 pivot build (4-step loop, fill in 45)
    #           46-51 SIMULATE | 52-60 LEARN | 61-64 DISCOVER | 65-67 breath (moment of truth)
    #           68-76 VERIFY (champion) | 77-81 SCORECARD | 82-87 outro
    COLD_END, TITLE_END = 8, 13
    HI_A = (22, 36)
    PIVOT_QUIET = (37, 38, 39)
    BUILD = (40, 45)
    STORY_END = 65
    DISC_BRIGHT = 61
    BREATH = (65, 66, 67)
    CHAMP = (68, 81)
    OUTRO = 82

    def is_hi(b: int) -> bool:
        return HI_A[0] <= b <= HI_A[1] or CHAMP[0] <= b <= CHAMP[1]

    # 1. Atmospheric pads & pumping 8th-note sub-bass
    for b in range(n_bars):
        t0 = b * bar
        chord, bass_m = prog[b % 4]
        if b < COLD_END:
            chord = [38, 50, 57, 62]
            bass_m = 38
            cutoff = 420.0 + b * 85.0
            gain = 0.16 if b < COLD_END - 1 else 0.19
        elif b < TITLE_END:
            cutoff, gain = 1950.0, 0.22
        elif b < PIVOT_QUIET[0]:
            cutoff, gain = 2300.0, 0.21
        elif b in PIVOT_QUIET:
            chord = [38, 50, 57, 62, 64] if b != PIVOT_QUIET[1] else [34, 46, 53, 58, 62]
            cutoff, gain = 900.0, 0.17
        elif b <= BUILD[1]:
            cutoff, gain = 1300.0 + (b - BUILD[0]) * 180.0, 0.19
        elif b < STORY_END:
            cutoff, gain = 1950.0 + (250.0 if b >= DISC_BRIGHT else 0.0), 0.20
        elif b in BREATH:
            cutoff, gain = 1600.0, 0.12
        elif b < OUTRO:
            chord = chord + [chord[-1] + 12]
            cutoff, gain = 3100.0, 0.25
        else:
            chord = [38, 50, 57, 62, 64, 69]
            bass_m = 38
            cutoff = max(420.0, 2000.0 - (b - OUTRO) * 450.0)
            gain = 0.23 * (1.0 - 0.18 * (b - OUTRO))

        pl, pr = synth_pad_chord(chord, bar + 0.35, cutoff=cutoff, gain=gain)
        add_stereo(buf_l, buf_r, pl, pr, t0)

        if COLD_END <= b < OUTRO and b not in PIVOT_QUIET:
            for step in range(8):
                ts = t0 + step * 0.25
                if b in BREATH and step >= 1:
                    continue
                g_sub = 0.22 if (step % 2 == 1) else 0.12
                bn = synth_arp_note(bass_m, 0.23, cutoff=310.0 if b < CHAMP[0] else 390.0, gain=g_sub)
                add_stereo(buf_l, buf_r, bn, bn, ts)

    # 2. Driving 16th-note sci-fi arpeggiator
    arp_patterns = [
        [62, 65, 69, 74, 69, 65, 62, 69, 62, 65, 69, 76, 74, 69, 65, 64],
        [58, 62, 65, 70, 65, 62, 58, 65, 58, 62, 65, 74, 70, 65, 62, 60],
        [60, 65, 69, 72, 69, 65, 60, 69, 60, 65, 69, 77, 72, 69, 65, 64],
        [60, 64, 67, 72, 67, 64, 60, 67, 60, 64, 67, 74, 72, 67, 64, 62],
    ]
    for b in range(COLD_END, OUTRO + 2):
        pat = arp_patterns[b % 4] if b < OUTRO else arp_patterns[0]
        octave_shift = 12 if is_hi(b) else 0
        if b < HI_A[0]:
            cutoff, gain = 1500.0, 0.145
        elif b < PIVOT_QUIET[0]:
            cutoff, gain = 2800.0, 0.145
        elif b in PIVOT_QUIET:
            cutoff, gain = 900.0, 0.07
        elif b <= BUILD[1]:
            cutoff, gain = 1300.0 + (b - BUILD[0]) * 250.0, 0.12
        elif b < CHAMP[0]:
            cutoff, gain = 2100.0 + (300.0 if b >= DISC_BRIGHT else 0.0), 0.145
        elif b < OUTRO:
            cutoff, gain = 3600.0, 0.145
        else:
            cutoff, gain = 950.0, (0.085 if b == OUTRO else 0.045)
        for s in range(16):
            if b in BREATH and s >= 2:
                continue
            ts = b * bar + s * 0.125
            note = synth_arp_note(pat[s] + octave_shift, 0.17, cutoff=cutoff, gain=gain)
            pan = 0.5 + 0.34 * math.sin(s * 0.85)
            add_stereo(buf_l, buf_r, note * (1.0 - pan * 0.42), note * (0.58 + pan * 0.42), ts)
            add_stereo(buf_l, buf_r, note * 0.28 * (0.58 + pan * 0.42), note * 0.28 * (1.0 - pan * 0.42), ts + 0.1875)

    # 3. Soaring hero lead melody over the VERIFY champion reveal, reprised on the scorecard
    lead_seq = [
        (0.0, 74, 1.0), (1.0, 76, 0.5), (1.5, 77, 0.5),
        (2.0, 74, 1.0), (3.0, 70, 1.0),
        (4.0, 72, 1.0), (5.0, 77, 0.5), (5.5, 79, 0.5),
        (6.0, 81, 1.5), (7.5, 79, 0.5),
        (8.0, 74, 2.2),
    ]
    for start, g_lead in [(136.0, 0.14), (154.0, 0.10)]:
        for lt_s, midi_n, dur_n in lead_seq:
            if start + lt_s >= 164.0:
                continue
            ll, lr = synth_lead_note(midi_n, dur_n + 0.2, gain=g_lead)
            add_stereo(buf_l, buf_r, ll, lr, start + lt_s)
            add_stereo(buf_l, buf_r, lr * 0.32, ll * 0.32, start + lt_s + 0.375)

    # 4. Percussion
    kick = synth_kick(0.74)
    snare = synth_snare(rng, 0.38)
    hat_c = synth_hat(rng, 0.095, open_hat=False)
    hat_o = synth_hat(rng, 0.115, open_hat=True)
    tick = synth_tick(rng, 0.24)

    # Cold-open clockwork urgency (0..7s)
    for k in range(44):
        ts = k * 0.25
        g_t = 0.65 if (k % 2 == 0) else 0.35
        pan_l = 0.9 if (k % 2 == 0) else 0.4
        add_stereo(buf_l, buf_r, tick * g_t * pan_l, tick * g_t * (1.3 - pan_l), ts)
    for bt in [0.0, 1.0, 2.0, 4.5, 5.5, 6.5, 7.5, 8.5, 9.0, 9.5, 10.0, 10.5]:
        add_stereo(buf_l, buf_r, kick * 0.58, kick * 0.58, bt)

    for b in range(COLD_END, OUTRO):
        t0 = b * bar
        if b in PIVOT_QUIET:
            add_stereo(buf_l, buf_r, kick * 0.55, kick * 0.55, t0)
            add_stereo(buf_l, buf_r, kick * 0.35, kick * 0.35, t0 + 0.375)
            for k in range(8):
                g_t = 0.40 if k % 2 == 0 else 0.22
                add_stereo(buf_l, buf_r, tick * g_t * 0.8, tick * g_t * 0.6, t0 + k * 0.25)
            continue
        for q in range(4):
            tq = t0 + q * beat
            if b in BREATH and q >= 1:
                continue
            add_stereo(buf_l, buf_r, kick, kick, tq)
            if is_hi(b) and q == 2:
                add_stereo(buf_l, buf_r, kick * 0.76, kick * 0.76, tq + 0.375)
            if b >= TITLE_END and q in (1, 3):
                add_stereo(buf_l, buf_r, snare, snare, tq)
            if b == BUILD[1] and q >= 2:
                for sub in (0.125, 0.25, 0.375):
                    add_stereo(buf_l, buf_r, snare * 0.55, snare * 0.55, tq + sub)
            if b >= TITLE_END:
                for sub in range(4):
                    th = tq + sub * 0.125
                    h_sig = hat_o if (sub == 2 and q in (1, 3)) else hat_c * (1.0 if sub == 0 else 0.52)
                    add_stereo(buf_l, buf_r, h_sig * 0.9, h_sig * 1.1, th)

    # 5. Risers, sub-impacts & BRAAAMs on every scene drop
    for rt, rdur, rg in [(9.3, 1.7, 0.36), (14.2, 1.8, 0.44), (42.2, 1.8, 0.34), (72.4, 1.6, 0.30),
                         (90.2, 1.8, 0.40), (134.2, 1.8, 0.52), (162.4, 1.6, 0.34)]:
        rl, rr = synth_riser(rng, dur=rdur, gain=rg)
        add_stereo(buf_l, buf_r, rl, rr, rt)

    for it, ig in [(4.5, 0.62), (11.0, 0.72), (16.0, 1.00), (26.0, 0.72), (44.0, 0.80), (74.0, 0.55),
                   (92.0, 0.84), (104.0, 0.62), (122.0, 0.66), (136.0, 1.05), (154.0, 0.80), (164.0, 0.86)]:
        il, ir = synth_impact(rng, gain=ig)
        add_stereo(buf_l, buf_r, il, ir, it)

    for bt, bm, bg in [(16.0, 38.0, 0.48), (44.0, 38.0, 0.36), (92.0, 38.0, 0.38), (136.0, 38.0, 0.54), (164.0, 38.0, 0.42)]:
        bl, br = synth_braaam(root_midi=bm, dur=2.5, gain=bg)
        add_stereo(buf_l, buf_r, bl, br, bt)

    # 6. Mastering fade + warm analog soft-clipper
    fade_in = np.minimum(1.0, np.arange(n_tot) / (0.20 * SR))
    fade_out = np.minimum(1.0, (n_tot - np.arange(n_tot)) / (2.5 * SR))
    env_master = fade_in * fade_out
    buf_l = np.tanh(buf_l * env_master * 0.90) * 0.93
    buf_r = np.tanh(buf_r * env_master * 0.90) * 0.93

    stereo = np.stack([buf_l, buf_r], axis=1)
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(out_wav), SR, pcm16)


def load_cinema_3d_fullbleed(path: Path, target_w: int = W + 240, target_h: int = H + 160) -> Image.Image:
    """Grade Warp 3D hero render into deep cinema obsidian (crushing studio navy cleanly, boosting plasma!)."""
    im = Image.open(path).convert("RGB")
    scale = max(target_w / im.width, target_h / im.height)
    nw, nh = int(round(im.width * scale)), int(round(im.height * scale))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - target_w) // 2
    y0 = (nh - target_h) // 2
    im = im.crop((x0, y0, x0 + target_w, y0 + target_h))

    arr = np.asarray(im, dtype=np.float32) / 255.0
    # Sample studio navy floor from darkest corners (so plasma touching an edge isn't sampled)
    corners = np.stack([
        np.median(arr[:24, :24].reshape(-1, 3), axis=0),
        np.median(arr[:24, -24:].reshape(-1, 3), axis=0),
        np.median(arr[-24:, :24].reshape(-1, 3), axis=0),
        np.median(arr[-24:, -24:].reshape(-1, 3), axis=0),
    ])
    lumas = corners.mean(axis=1)
    bg = np.median(corners[lumas <= np.percentile(lumas, 55)], axis=0)

    # Smooth shadow-toe crush: pull studio navy smoothly down to deep space (#040710) while keeping plasma luminous!
    diff = arr - bg[None, None, :]
    dist = np.sqrt(1.25 * diff[..., 0] ** 2 + 1.25 * diff[..., 1] ** 2 + 0.85 * diff[..., 2] ** 2)
    keep = np.clip((dist - 0.045) / 0.16, 0.0, 1.0)
    keep = keep * keep * (3.0 - 2.0 * keep)

    dark_bg = np.array([BG_DARK[0] / 255.0, BG_DARK[1] / 255.0, BG_DARK[2] / 255.0], dtype=np.float32)
    graded = dark_bg[None, None, :] * (1.0 - keep[..., None]) + arr * keep[..., None]
    # Lift mid-highlights & saturation gently
    graded = np.clip((graded - 0.02) * 1.12 + 0.02, 0.0, 1.0)
    out = Image.fromarray((graded * 255.0).astype(np.uint8), mode="RGB")
    out = ImageEnhance.Color(out).enhance(1.18)
    return out


def load_keyed_floating_3d(path: Path, target_w: int, target_h: int) -> Image.Image:
    """Cleanly key floating 3D thruster (cv2_v3p_05) with zero muddy blue oval halo."""
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    h, w, _ = arr.shape

    # Estimate smooth radial navy studio background from border strips
    top = arr[:16, :, :].reshape(-1, 3)
    bot = arr[-16:, :, :].reshape(-1, 3)
    lft = arr[:, :16, :].reshape(-1, 3)
    rgt = arr[:, -16:, :].reshape(-1, 3)
    bg_edge = np.median(np.concatenate([top, bot, lft, rgt], axis=0), axis=0)

    # Studio background in these renders has a mild center brightening (~+14% in center)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / (w - 1) - 0.5) * 2.0
    ny = (yy / (h - 1) - 0.5) * 2.0
    r2 = nx * nx + ny * ny
    bg_field = bg_edge[None, None, :] * (1.0 + 0.14 * np.exp(-r2 * 1.6))[..., None]

    diff = arr - bg_field
    # Chromatic + luminance distance from studio navy
    dist = np.sqrt(1.35 * diff[..., 0] ** 2 + 1.35 * diff[..., 1] ** 2 + 0.90 * diff[..., 2] ** 2)
    alpha = np.clip((dist - 0.055) / 0.11, 0.0, 1.0)
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)

    # Keep interior solid core opaque (prevent any dark blue inner magnet pixels from becoming translucent)
    # Using a gentle spatial fill only inside the central hardware silhouette where red/gold/white surround it
    alpha_im = Image.fromarray((alpha * 255.0).astype(np.uint8), mode="L")
    alpha_soft = alpha_im.filter(ImageFilter.GaussianBlur(radius=1.2))
    alpha = np.asarray(alpha_soft, dtype=np.float32) / 255.0

    # Smooth outer margin fade so no edge seam ever appears
    edge_x = np.minimum(xx / (0.06 * w), (w - 1 - xx) / (0.06 * w))
    edge_y = np.minimum(yy / (0.06 * h), (h - 1 - yy) / (0.06 * h))
    alpha *= np.clip(np.minimum(edge_x, edge_y), 0.0, 1.0)

    rgb = np.clip(arr * 1.06, 0.0, 1.0)
    out_rgb = ImageEnhance.Contrast(Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")).enhance(1.14)
    out_rgb = ImageEnhance.Color(out_rgb).enhance(1.18)
    out = out_rgb.convert("RGBA")
    out.putalpha(Image.fromarray((alpha * 255.0).astype(np.uint8), mode="L"))

    scale = min(target_w / w, target_h / h)
    return out.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)


def load_powis_frames(target_size: int = 720) -> list[Image.Image]:
    """Extract all 56 real rotating Penning spoke frames from powis2025_spoke_animation.gif."""
    gif_path = ROOT / "modern/paper/figures/powis2025_spoke_animation.gif"
    im = Image.open(gif_path)
    frames: list[Image.Image] = []
    for i in range(getattr(im, "n_frames", 56)):
        im.seek(i)
        crop = im.convert("RGB").crop((82, 63, 395, 376))
        crop = ImageEnhance.Contrast(crop).enhance(1.18)
        crop = ImageEnhance.Color(crop).enhance(1.22)
        crop = crop.resize((target_size, target_size), Image.Resampling.LANCZOS)
        frames.append(crop)
    return frames


def load_hd_movie_panels(
    mp4_path: Path,
    y0: int,
    y1: int,
    panel_boxes_x: list[tuple[int, int]],
    panel_w: int,
    panel_h: int,
) -> list[list[Image.Image]]:
    """Extract exact 1:1 physical plasma panels from a 2080x1144 GraPHIC HD movie."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(mp4_path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    fw, fh = 2080, 1144
    frame_bytes = fw * fh * 3
    n_f = len(raw) // frame_bytes
    panels: list[list[Image.Image]] = [[] for _ in panel_boxes_x]
    for i in range(n_f):
        arr = np.frombuffer(raw, dtype=np.uint8, count=frame_bytes, offset=i * frame_bytes).reshape((fh, fw, 3))
        for k, (x0, x1) in enumerate(panel_boxes_x):
            crop = Image.fromarray(arr[y0:y1, x0:x1]).resize((panel_w, panel_h), Image.Resampling.LANCZOS)
            crop = ImageEnhance.Contrast(crop).enhance(1.10)
            crop = ImageEnhance.Color(crop).enhance(1.08)
            panels[k].append(crop)
    return panels


# ---------------------------------------------------------------------------
# Worker Initialization & Precomputed Cinema Lighting / Grain / Vignette
# ---------------------------------------------------------------------------
G: dict[str, Any] = {}


def make_radial_glow(diameter: int, rgb: tuple[int, int, int], peak_alpha: int, power: float = 2.5) -> Image.Image:
    yy, xx = np.mgrid[0:diameter, 0:diameter].astype(np.float32)
    r = np.sqrt(((xx / (diameter - 1) - 0.5) * 2.0) ** 2 + ((yy / (diameter - 1) - 0.5) * 2.0) ** 2)
    a = np.clip(1.0 - r, 0.0, 1.0) ** power
    arr = np.zeros((diameter, diameter, 4), dtype=np.uint8)
    arr[..., 0] = rgb[0]
    arr[..., 1] = rgb[1]
    arr[..., 2] = rgb[2]
    arr[..., 3] = (a * peak_alpha).astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def make_anamorphic_flare(width: int, height: int, rgb: tuple[int, int, int]) -> Image.Image:
    """Horizontal cinema lens streak with hot white core."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx / (width - 1) - 0.5) * 2.0
    ny = (yy / (height - 1) - 0.5) * 2.0
    streak = np.exp(-(ny * 7.5) ** 2) * np.exp(-(nx * 1.45) ** 2)
    core = np.exp(-(ny * 2.2) ** 2 - (nx * 4.5) ** 2)
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    for c in range(3):
        val = np.clip(rgb[c] * streak + 255.0 * core * 0.85, 0, 255)
        arr[..., c] = val.astype(np.uint8)
    alpha = np.clip((streak * 0.92 + core * 0.95) * 255.0, 0, 255)
    arr[..., 3] = alpha.astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def init_worker(shared_assets: dict[str, Any]) -> None:
    G.update(shared_assets)
    G["fonts"] = {}

    # Deep defocused atmospheric bokeh sprites (strictly behind hero & typography!)
    G["bokeh_cyan"] = make_radial_glow(160, CYAN, 34, power=2.0)
    G["bokeh_amber"] = make_radial_glow(140, AMBER, 28, power=2.0)
    G["bokeh_violet"] = make_radial_glow(150, VIOLET, 30, power=2.0)
    rng = np.random.default_rng(2026)
    n_b = 18
    G["bx"] = rng.uniform(0.0, W, n_b)
    G["by"] = rng.uniform(0.0, H, n_b)
    G["bs"] = rng.uniform(0.45, 1.35, n_b)
    G["bc"] = rng.choice([0, 0, 1, 2], size=n_b)

    # Large atmospheric glows
    G["glow_cyan"] = make_radial_glow(1300, (14, 175, 245), 76, power=2.6)
    G["glow_amber"] = make_radial_glow(1100, (250, 165, 20), 62, power=2.6)
    G["glow_emerald"] = make_radial_glow(1100, (16, 205, 145), 62, power=2.6)
    G["glow_violet"] = make_radial_glow(1100, (135, 70, 245), 64, power=2.6)
    G["glow_coral"] = make_radial_glow(1150, (245, 65, 65), 70, power=2.6)

    # Anamorphic flares
    G["flare_cyan"] = make_anamorphic_flare(W, 240, CYAN)
    G["flare_amber"] = make_anamorphic_flare(W, 240, AMBER)
    G["flare_emerald"] = make_anamorphic_flare(W, 240, EMERALD)

    # Smooth horizontal left scrim for full-bleed 3D shots (guarantees ultra-clean white text contrast)
    xs = np.linspace(0.0, 1.0, W, dtype=np.float32)
    scrim_a = 238.0 * np.clip((0.80 - xs) / 0.46, 0.0, 1.0) ** 0.85
    scrim = np.zeros((H, W, 4), dtype=np.uint8)
    scrim[..., 0], scrim[..., 1], scrim[..., 2] = BG_DARK
    scrim[..., 3] = scrim_a[None, :].astype(np.uint8)
    G["left_scrim"] = Image.fromarray(scrim, mode="RGBA")

    # Bottom gradient scrim for full-bleed lower-third text
    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)
    bot_a = np.where(ys > 0.45, 232.0 * (np.maximum(0.0, ys - 0.45) / 0.55) ** 1.5, 0.0)
    bscrim = np.zeros((H, W, 4), dtype=np.uint8)
    bscrim[..., 0], bscrim[..., 1], bscrim[..., 2] = BG_DARK
    bscrim[..., 3] = bot_a[:, None].astype(np.uint8)
    G["bot_scrim"] = Image.fromarray(bscrim, mode="RGBA")

    # Cinema vignette multiplier (gentle edges so top headers stay razor-bright!)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vnx = (xx / (W - 1) - 0.5) * 2.0
    vny = (yy / (H - 1) - 0.5) * 2.0
    vr2 = (vnx * 0.80) ** 2 + (vny * 0.85) ** 2
    G["vignette"] = np.clip(1.0 - 0.24 * (vr2 ** 1.5), 0.72, 1.0)[..., None].astype(np.float32)

    # Subtle static spatial dither (eliminates 8-bit dark glow banding without bloating H.264 bitrate!)
    grng = np.random.default_rng(909)
    G["grain"] = grng.normal(0.0, 1.1, size=(H, W, 1)).astype(np.float32)
    init_story_assets()


def init_story_assets() -> None:
    """Precompute narrative-scene assets (discovery grid, neural-net layout)."""
    G["flare_violet"] = make_anamorphic_flare(W, 240, VIOLET)
    G["glow_violet_sm"] = make_radial_glow(700, (135, 70, 245), 70, power=2.4)

    # DISCOVER: 8,192 candidate designs as a 128 x 64 dot field (10 px cells)
    drng = np.random.default_rng(8192)
    score = drng.beta(2.0, 5.0, size=(DISC_ROWS, DISC_COLS)).astype(np.float32)
    cols = np.arange(DISC_COLS, dtype=np.float32)[None, :] / (DISC_COLS - 1)
    key = 0.80 * cols + 0.20 * drng.random((DISC_ROWS, DISC_COLS)).astype(np.float32)
    fin_idx = np.argsort(score.ravel())[::-1][:21]
    fin = np.zeros(DISC_ROWS * DISC_COLS, dtype=bool)
    fin[fin_idx] = True
    G["disc_score"] = score
    G["disc_norm"] = np.clip((score - score.min()) / (score.max() - score.min()), 0.0, 1.0) ** 1.6
    G["disc_key"] = key
    G["disc_fin"] = fin.reshape(DISC_ROWS, DISC_COLS)
    G["disc_fin_rc"] = [(int(i) // DISC_COLS, int(i) % DISC_COLS) for i in fin_idx]
    yy, xx = np.mgrid[0:DISC_CELL, 0:DISC_CELL].astype(np.float32) + 0.5
    rr = np.sqrt((xx - DISC_CELL / 2) ** 2 + (yy - DISC_CELL / 2) ** 2)
    dot = np.clip(3.4 - rr + 0.5, 0.0, 1.0)
    G["disc_mask"] = np.tile(dot, (DISC_ROWS, DISC_COLS)).astype(np.float32)

    # LEARN: neural-operator diagram node layout
    layers_x = [770, 900, 1030, 1160]
    counts = [6, 8, 8, 5]
    y_mid, span = 400, 300
    nodes = []
    for lx, n in zip(layers_x, counts):
        ys = [y_mid - span / 2 + span * (k + 0.5) / n for k in range(n)]
        nodes.append([(lx, int(y)) for y in ys])
    G["nn_nodes"] = nodes


def get_font(style: str, size: int) -> ImageFont.FreeTypeFont:
    key = (style, size)
    f = G["fonts"].get(key)
    if f is None:
        if style == "heavy":
            f = ImageFont.truetype(FONT_AVENIR, size, index=8)
        elif style == "bold":
            f = ImageFont.truetype(FONT_AVENIR, size, index=0)
        elif style == "demi":
            f = ImageFont.truetype(FONT_AVENIR, size, index=2)
        elif style == "med":
            f = ImageFont.truetype(FONT_AVENIR, size, index=5)
        elif style == "cond_heavy":
            f = ImageFont.truetype(FONT_COND, size, index=8)
        elif style == "cond_bold":
            f = ImageFont.truetype(FONT_COND, size, index=0)
        elif style == "mono_bold":
            f = ImageFont.truetype(FONT_MONO, size, index=1)
        elif style == "mono":
            f = ImageFont.truetype(FONT_MONO, size, index=0)
        else:
            f = ImageFont.truetype(FONT_AVENIR, size, index=0)
        G["fonts"][key] = f
    return f


# ---------------------------------------------------------------------------
# Cinema Primitives (Optical Bloom, Clean Glass, Zero-Overlap Typography)
# ---------------------------------------------------------------------------
def paste_centered(canvas: Image.Image, sprite: Image.Image, cx: int, cy: int, opacity: float = 1.0) -> None:
    if opacity <= 0.005:
        return
    if opacity < 0.995:
        sp = sprite.copy()
        sp.putalpha(sp.getchannel("A").point(lambda v: int(v * opacity)))
    else:
        sp = sprite
    x0 = int(cx - sp.width // 2)
    y0 = int(cy - sp.height // 2)
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    cw, ch = min(sp.width - sx0, W - dx0), min(sp.height - sy0, H - dy0)
    if cw > 0 and ch > 0:
        canvas.alpha_composite(sp, (dx0, dy0), (sx0, sy0, sx0 + cw, sy0 + ch))


def paste_scaled_rgba(
    canvas: Image.Image,
    sprite: Image.Image,
    cx: float,
    cy: float,
    zoom: float,
    opacity: float = 1.0,
) -> None:
    if opacity <= 0.005:
        return
    nw = max(4, int(round(sprite.width * zoom)))
    nh = max(4, int(round(sprite.height * zoom)))
    resized = sprite.resize((nw, nh), Image.Resampling.BILINEAR)
    if opacity < 0.995:
        resized.putalpha(resized.getchannel("A").point(lambda v: int(v * opacity)))
    x0 = int(round(cx - nw / 2))
    y0 = int(round(cy - nh / 2))
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    cw, ch = min(nw - sx0, W - dx0), min(nh - sy0, H - dy0)
    if cw > 0 and ch > 0:
        canvas.alpha_composite(resized, (dx0, dy0), (sx0, sy0, sx0 + cw, sy0 + ch))


def paste_fullbleed_rgb(
    canvas: Image.Image,
    bg_img: Image.Image,
    zoom: float = 1.0,
    pan_x: float = 0.0,
    pan_y: float = 0.0,
    opacity: float = 1.0,
) -> None:
    """Full-bleed 1920x1080 camera crop with smooth sub-pixel Ken Burns zoom & pan."""
    if opacity <= 0.005:
        return
    # Crop box in source coords
    src_w = W / zoom
    src_h = H / zoom
    cx = bg_img.width * 0.5 + pan_x
    cy = bg_img.height * 0.5 + pan_y
    x0 = max(0.0, min(bg_img.width - src_w, cx - src_w * 0.5))
    y0 = max(0.0, min(bg_img.height - src_h, cy - src_h * 0.5))
    cropped = bg_img.crop((x0, y0, x0 + src_w, y0 + src_h)).resize((W, H), Image.Resampling.BILINEAR)
    if opacity >= 0.995:
        canvas.paste(cropped.convert("RGBA"), (0, 0))
    else:
        rgba = cropped.convert("RGBA")
        rgba.putalpha(Image.new("L", (W, H), int(255 * opacity)))
        canvas.alpha_composite(rgba, (0, 0))


def draw_text(
    draw: ImageDraw.ImageDraw,
    pos: tuple[float, float],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int],
    alpha: float = 1.0,
    anchor: str = "la",
    shadow: bool = True,
) -> None:
    a = int(round(clamp01(alpha) * 255))
    if a <= 2:
        return
    x, y = int(round(pos[0])), int(round(pos[1]))
    if shadow:
        draw.text((x, y + 4), text, font=font, fill=(1, 3, 8, int(a * 0.82)), anchor=anchor)
        draw.text((x + 2, y + 2), text, font=font, fill=(1, 3, 8, int(a * 0.55)), anchor=anchor)
    draw.text((x, y), text, font=font, fill=(fill[0], fill[1], fill[2], a), anchor=anchor)


def draw_accent_tag(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    accent: tuple[int, int, int],
    alpha: float = 1.0,
    font_size: int = 28,
    centered: bool = False,
    right_align: bool = False,
) -> int:
    """Clean, high-readability editorial badge (NO clunky thick neon borders)."""
    a = clamp01(alpha)
    if a <= 0.01:
        return 0
    f = get_font("mono_bold", font_size)
    bbox = draw.textbbox((0, 0), text, font=f)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 24, 12
    pw, ph = tw + 2 * pad_x, th + 2 * pad_y
    if right_align:
        x0 = x - pw
    elif centered:
        x0 = x - pw // 2
    else:
        x0 = x
    y0 = y
    draw.rounded_rectangle(
        [x0, y0, x0 + pw, y0 + ph],
        radius=12,
        fill=(accent[0] // 6, accent[1] // 6, accent[2] // 6, int(205 * a)),
        outline=(accent[0], accent[1], accent[2], int(165 * a)),
        width=2,
    )
    draw.text(
        (x0 + pw // 2, y0 + ph // 2),
        text,
        font=f,
        fill=(min(255, accent[0] + 65), min(255, accent[1] + 65), min(255, accent[2] + 65), int(255 * a)),
        anchor="mm",
    )
    return pw


def draw_monolith(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    accent: tuple[int, int, int],
    alpha: float = 1.0,
    radius: int = 22,
    fill_alpha: int = 195,
) -> None:
    """Sleek Apple-keynote smoked obsidian monolith (subtle dark hairline + luminous top edge)."""
    a = clamp01(alpha)
    if a <= 0.01:
        return
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=radius,
        fill=(9, 15, 27, int(fill_alpha * a)),
        outline=(44, 58, 82, int(225 * a)),
        width=2,
    )
    # Crisp luminous top light bar
    draw.rectangle(
        [x0 + 28, y0, x0 + min(180, (x1 - x0) // 2), y0 + 4],
        fill=(accent[0], accent[1], accent[2], int(245 * a)),
    )


def draw_deep_atmosphere(canvas: Image.Image, t: float, scene: str) -> None:
    """Deep-space atmospheric glow + soft defocused bokeh strictly in the background layer."""
    beat_pulse = math.exp(-((t % 0.5) * 8.0)) if 16.0 <= t <= 164.0 else 0.0

    if scene == "cold":
        paste_centered(canvas, G["glow_coral"], int(W * 0.50), int(H * 0.50), 0.30 + 0.35 * seg_p(t, 4.5, 11.0))
    elif scene == "title":
        paste_centered(canvas, G["glow_cyan"], int(W * 0.68), int(H * 0.50), 0.78 + 0.14 * beat_pulse)
        paste_centered(canvas, G["glow_amber"], int(W * 0.18), int(H * 0.72), 0.28)
    elif scene == "speed":
        paste_centered(canvas, G["glow_violet"], int(W * 0.26), int(H * 0.52), 0.58 + 0.14 * beat_pulse)
        paste_centered(canvas, G["glow_cyan"], int(W * 0.75), int(H * 0.48), 0.52 + 0.12 * beat_pulse)
    elif scene == "pivot":
        paste_centered(canvas, G["glow_amber"], int(W * 0.50), int(H * 0.55), 0.40 + 0.10 * beat_pulse)
        paste_centered(canvas, G["glow_cyan"], int(W * 0.50), int(H * 0.30), 0.30)
    elif scene == "simulate":
        paste_centered(canvas, G["glow_amber"], int(W * 0.30), int(H * 0.45), 0.45 + 0.12 * beat_pulse)
        paste_centered(canvas, G["glow_cyan"], int(W * 0.75), int(H * 0.50), 0.40 + 0.12 * beat_pulse)
    elif scene == "learn":
        paste_centered(canvas, G["glow_emerald"], int(W * 0.50), int(H * 0.38), 0.55 + 0.14 * beat_pulse)
        paste_centered(canvas, G["glow_amber"], int(W * 0.15), int(H * 0.45), 0.30)
    elif scene == "discover":
        paste_centered(canvas, G["glow_violet"], int(W * 0.50), int(H * 0.50), 0.55 + 0.12 * beat_pulse)
    elif scene == "verify":
        paste_centered(canvas, G["glow_cyan"], int(W * 0.28), int(H * 0.55), 0.85 + 0.18 * beat_pulse)
        paste_centered(canvas, G["glow_amber"], int(W * 0.74), int(H * 0.48), 0.52)
    elif scene == "scorecard":
        paste_centered(canvas, G["glow_amber"], int(W * 0.30), int(H * 0.55), 0.42 + 0.10 * beat_pulse)
        paste_centered(canvas, G["glow_cyan"], int(W * 0.72), int(H * 0.50), 0.48 + 0.10 * beat_pulse)
    elif scene == "outro":
        paste_centered(canvas, G["glow_cyan"], int(W * 0.50), int(H * 0.44), 0.72)
        paste_centered(canvas, G["glow_emerald"], int(W * 0.50), int(H * 0.72), 0.36)

    # Soft, large, defocused background bokeh orbs (never sharp dots over text)
    if scene not in ("families", "discover"):
        sprites = [G["bokeh_cyan"], G["bokeh_amber"], G["bokeh_violet"]]
        bx = (G["bx"] + t * 24.0 * G["bs"]) % (W + 200) - 100
        by = (G["by"] + np.sin(t * 0.45 + G["bx"] * 0.006) * 28.0) % H
        for i in range(len(bx)):
            sp = sprites[G["bc"][i]]
            paste_centered(canvas, sp, int(bx[i]), int(by[i]), opacity=0.45 + 0.18 * beat_pulse)


def apply_cinema_post(canvas_rgb: Image.Image, frame_idx: int, bloom_strength: float = 0.24) -> bytes:
    """Fast real-time cinema post-processing: bright-pass optical bloom + vignette + subtle film grain."""
    arr = np.asarray(canvas_rgb, dtype=np.float32)

    if bloom_strength > 0.01:
        small = canvas_rgb.resize((W // 8, H // 8), Image.Resampling.BILINEAR)
        s_arr = np.asarray(small, dtype=np.float32)
        luma = 0.299 * s_arr[..., 0] + 0.587 * s_arr[..., 1] + 0.114 * s_arr[..., 2]
        mask = np.clip((luma - 125.0) / 130.0, 0.0, 1.0)[..., None]
        hi = Image.fromarray((s_arr * mask).astype(np.uint8), mode="RGB").filter(ImageFilter.GaussianBlur(radius=5.5))
        bloom = np.asarray(hi.resize((W, H), Image.Resampling.BILINEAR), dtype=np.float32)
        arr = arr + bloom * bloom_strength

    arr *= G["vignette"]
    arr = np.clip(arr + G["grain"], 0.0, 255.0)
    return arr.astype(np.uint8).tobytes()


def draw_anamorphic_drop(canvas: Image.Image, t: float, drops: list[tuple[float, str, float]]) -> None:
    """Horizontal anamorphic optical lens flare + brief gentle luminance bloom on major drops."""
    for dt_mark, color_name, strength in drops:
        dt = t - dt_mark
        if 0.0 <= dt < 0.42:
            u = (1.0 - dt / 0.42) ** 2.2
            flare = G[f"flare_{color_name}"]
            paste_centered(canvas, flare, W // 2, H // 2, opacity=min(1.0, strength * u))
            if dt < 0.14:
                fu = (1.0 - dt / 0.14) ** 2.0
                overlay = Image.new("RGBA", (W, H), (225, 245, 255, int(110 * strength * fu)))
                canvas.alpha_composite(overlay)


def draw_minimal_cinema_bar(draw: ImageDraw.ImageDraw, t: float) -> None:
    """Ultra-clean 3px cinema progress line along the very bottom."""
    if t < 16.0 or t > DURATION - 1.5:
        return
    a = min(seg_p(t, 16.0, 16.6), 1.0 - seg_p(t, DURATION - 2.5, DURATION - 1.5))
    y = H - 14
    x0, x1 = 64, W - 64
    draw.line([(x0, y), (x1, y)], fill=(30, 42, 62, int(210 * a)), width=3)
    xp = int(x0 + (x1 - x0) * clamp01(t / DURATION))
    draw.line([(x0, y), (xp, y)], fill=(CYAN[0], CYAN[1], CYAN[2], int(235 * a)), width=3)


# ---------------------------------------------------------------------------
# Narrative helpers (chapter labels, plain-English headlines, 4-step loop HUD)
# ---------------------------------------------------------------------------
def fit_font(draw: ImageDraw.ImageDraw, text: str, style: str, size: int, max_w: int) -> ImageFont.FreeTypeFont:
    """Largest font <= size whose rendered width fits max_w (guarantees no edge clipping)."""
    s = size
    while s > 18:
        f = get_font(style, s)
        if draw.textlength(text, font=f) <= max_w:
            return f
        s -= 2
    return get_font(style, s)


def draw_headline(draw: ImageDraw.ImageDraw, text: str, alpha: float, color: tuple[int, int, int] = WHITE,
                  size: int = 56, y: int = 152) -> None:
    """Centered plain-English caption that tells the viewer what this beat means."""
    f = fit_font(draw, text, "heavy", size, W - 200)
    draw_text(draw, (W // 2, y), text, f, color, alpha=alpha, anchor="mm")


def draw_chapter_label(draw: ImageDraw.ImageDraw, text: str, alpha: float, color: tuple[int, int, int] = CYAN_BRIGHT) -> None:
    draw_text(draw, (96, 36), text, get_font("mono_bold", 30), color, alpha=alpha, anchor="la")


def draw_check(draw: ImageDraw.ImageDraw, cx: float, cy: float, s: float, color: tuple[int, int, int], alpha: float) -> None:
    a = int(255 * clamp01(alpha))
    if a <= 2:
        return
    pts = [(cx - 0.42 * s, cy + 0.02 * s), (cx - 0.12 * s, cy + 0.32 * s), (cx + 0.44 * s, cy - 0.30 * s)]
    draw.line(pts, fill=(color[0], color[1], color[2], a), width=max(3, int(s * 0.18)), joint="curve")


def draw_pipeline(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    scale: float,
    active: int,
    alpha: float,
    reveal: list[float] | None = None,
    desc_alpha: float = 0.0,
    flash: float = 0.0,
) -> None:
    """The SIMULATE -> LEARN -> DISCOVER -> VERIFY loop.

    active = -1: all steps shown in their own colors (introduction)
    active = 0..3: current step filled, earlier steps checked, later steps dimmed (HUD)
    active = 4: every step checked (recap)
    """
    if alpha <= 0.01:
        return
    pw, ph, gap = int(300 * scale), int(66 * scale), int(72 * scale)
    total = 4 * pw + 3 * gap
    x_start = cx - total / 2
    f_lbl = get_font("heavy", max(14, int(31 * scale)))
    f_num = get_font("mono_bold", max(12, int(26 * scale)))
    for i, (name, col) in enumerate(PIPE_STEPS):
        r = 1.0 if reveal is None else clamp01(reveal[i])
        a = alpha * r
        x0 = int(x_start + i * (pw + gap))
        y0 = int(cy - ph / 2)
        x1, y1 = x0 + pw, y0 + ph
        bright = (min(255, col[0] + 60), min(255, col[1] + 60), min(255, col[2] + 60))
        if a > 0.01:
            if active < 0:
                state = "neutral"
            elif i < active:
                state = "done"
            elif i == active:
                state = "active"
            else:
                state = "future"

            if state == "active":
                fill = (col[0], col[1], col[2], int(242 * a))
                outline = (*bright, int(255 * a))
                txt = BG_DARK
                badge_fill, badge_txt = (BG_DARK[0], BG_DARK[1], BG_DARK[2], int(225 * a)), bright
            elif state in ("done", "neutral"):
                fill = (col[0] // 6, col[1] // 6, col[2] // 6, int(220 * a))
                outline = (col[0], col[1], col[2], int(215 * a))
                txt = bright if state == "done" else WHITE
                badge_fill, badge_txt = (col[0], col[1], col[2], int(240 * a)), BG_DARK
            else:
                fill = (10, 16, 28, int(205 * a))
                outline = (58, 74, 100, int(215 * a))
                txt = SUBTLE
                badge_fill, badge_txt = (40, 52, 74, int(230 * a)), SUBTLE

            if state == "active" and flash > 0.01:
                e = int(18 * scale * (1.0 - flash)) + 3
                draw.rounded_rectangle([x0 - e, y0 - e, x1 + e, y1 + e], radius=ph // 2 + e - 2,
                                       outline=(col[0], col[1], col[2], int(230 * flash * a)), width=3)
            draw.rounded_rectangle([x0, y0, x1, y1], radius=ph // 2 - 2, fill=fill, outline=outline, width=max(2, int(3 * scale)))

            badge = int(ph * 0.62)
            name_w = draw.textlength(name, font=f_lbl)
            content_w = badge + int(14 * scale) + name_w
            bx = x0 + (pw - content_w) / 2
            bcy = (y0 + y1) / 2
            draw.ellipse([bx, bcy - badge / 2, bx + badge, bcy + badge / 2], fill=badge_fill)
            if state == "done" or active == 4:
                draw_check(draw, bx + badge / 2, bcy, badge * 0.62, badge_txt, a)
            else:
                draw.text((bx + badge / 2, bcy + 1), str(i + 1), font=f_num,
                          fill=(badge_txt[0], badge_txt[1], badge_txt[2], int(255 * a)), anchor="mm")
            draw.text((bx + badge + int(14 * scale), bcy + 1), name, font=f_lbl,
                      fill=(txt[0], txt[1], txt[2], int(255 * a)), anchor="lm")

        if desc_alpha * r > 0.01:
            for k, line in enumerate(PIPE_DESC[i]):
                draw_text(draw, ((x0 + x1) / 2, y1 + 50 + k * 46), line, get_font("bold", 33),
                          WHITE if k == 0 else LIGHT, alpha=desc_alpha * r, anchor="mm")

        if i < 3:
            ra = alpha * (1.0 if reveal is None else clamp01(reveal[i + 1]))
            if ra > 0.01:
                ax0, ax1 = x1 + gap * 0.22, x1 + gap * 0.70
                hs = 11 * scale
                draw.line([(ax0, cy), (ax1, cy)], fill=(130, 150, 182, int(230 * ra)), width=max(2, int(4 * scale)))
                draw.polygon([(ax1 + hs * 0.55, cy), (ax1 - hs * 0.45, cy - hs * 0.75), (ax1 - hs * 0.45, cy + hs * 0.75)],
                             fill=(130, 150, 182, int(230 * ra)))


def pipeline_step_at(t: float) -> int:
    step = 0
    for k, ts in enumerate(STEP_TIMES[:4]):
        if t >= ts:
            step = k
    return step


# ---------------------------------------------------------------------------
# SCENE RENDERERS
# ---------------------------------------------------------------------------
def render_cold(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float) -> None:
    """0.0 – 8.0s: THE PROBLEM — why thruster design has been stuck."""
    dens = G["dens_163"][min(149, int(t * 14))]
    bg_mood = dens.resize((W, H), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=14))
    bg_rgba = bg_mood.convert("RGBA")
    bg_rgba.putalpha(Image.new("L", (W, H), int(48 * seg_p(t, 0.0, 1.5))))
    canvas.alpha_composite(bg_rgba)
    draw = ImageDraw.Draw(canvas, "RGBA")

    if t < 2.5:
        p1 = ease_out_quint(seg_p(t, 0.12, 0.80))
        p2 = ease_out_quint(seg_p(t, 0.85, 1.45))
        fade = 1.0 - ease_in_out_cubic(seg_p(t, 2.25, 2.50))
        draw_text(draw, (W // 2, 470 + int((1 - p1) * 32)), "TO BUILD A BETTER THRUSTER,",
                  get_font("heavy", 96), WHITE, alpha=p1 * fade, anchor="mm")
        draw_text(draw, (W // 2, 590 + int((1 - p2) * 26)), "YOU FIRST HAVE TO SIMULATE ITS PLASMA.",
                  get_font("bold", 54), CYAN_BRIGHT, alpha=p2 * fade, anchor="mm")
    elif t < 5.5:
        p = ease_out_quint(seg_p(t, 2.50, 3.05))
        fade = 1.0 - ease_in_out_cubic(seg_p(t, 5.22, 5.50))
        val = int(round(60000 * ease_out_quint(seg_p(t, 2.55, 3.65))))
        draw_text(draw, (W // 2, 238), "THE PROBLEM", get_font("mono_bold", 34), CORAL, alpha=p * fade, anchor="mm")
        draw_text(draw, (W // 2, 438), f"{val:,}", get_font("heavy", 230), CORAL, alpha=p * fade, anchor="mm")
        draw_text(draw, (W // 2, 616), "CPU CORE-HOURS FOR ONE TRUE-PHYSICS SIMULATION",
                  get_font("heavy", 54), WHITE, alpha=p * fade, anchor="mm")
        p_sub = ease_out_cubic(seg_p(t, 3.45, 4.0))
        draw_text(draw, (W // 2, 720), "So the field fakes the physics —",
                  get_font("bold", 44), LIGHT, alpha=p_sub * fade, anchor="mm")
        p_sub2 = ease_out_cubic(seg_p(t, 4.0, 4.5))
        draw_text(draw, (W // 2, 786), "or only ever tests a handful of designs.",
                  get_font("bold", 44), LIGHT, alpha=p_sub2 * fade, anchor="mm")
    else:
        u = seg_p(t, 5.50, 8.0)
        p = ease_out_quint(seg_p(t, 5.50, 5.95))
        fade = 1.0 - ease_in_out_cubic(seg_p(t, 7.70, 8.0))
        rad = int(140 + u * 1100)
        ring_a = int(205 * (1.0 - u) ** 1.3 * fade)
        draw.ellipse([W // 2 - rad, H // 2 - rad, W // 2 + rad, H // 2 + rad], outline=(CYAN[0], CYAN[1], CYAN[2], ring_a), width=5)
        paste_centered(canvas, G["flare_cyan"], W // 2, H // 2 - 12, opacity=0.72 * (1.0 - u * 0.55) * fade)
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw_text(draw, (W // 2, H // 2 - 28), "NOT ANYMORE.",
                  get_font("heavy", int(156 + 24 * u)), WHITE, alpha=p * fade, anchor="mm")
        draw_text(draw, (W // 2, H // 2 + 115), "REAL PHYSICS.   GPU SPEED.   NO FAKE CONSTANTS.",
                  get_font("bold", 40), CYAN_BRIGHT, alpha=ease_out_cubic(seg_p(t, 5.90, 6.40)) * fade, anchor="mm")


def render_title(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float) -> None:
    """8.0 – 14.0s: HERO TITLE DROP — GraPHIC + keyed floating 3D thruster."""
    lt = t - 8.0
    p_hero = ease_out_cubic(seg_p(lt, 0.0, 0.9))
    fade = 1.0 - ease_in_out_cubic(seg_p(lt, 5.55, 6.0))

    paste_centered(canvas, G["glow_cyan"], 1390, 540, opacity=0.88 * p_hero * fade)
    zoom = lerp(0.96, 1.12, lt / 6.0)
    paste_scaled_rgba(canvas, G["hero_v3p05_keyed"], cx=1400 - 30 * (lt / 6.0), cy=540, zoom=zoom, opacity=p_hero * fade)
    draw = ImageDraw.Draw(canvas, "RGBA")

    p_t = ease_out_quint(seg_p(lt, 0.0, 0.72))
    x0 = 104
    draw_accent_tag(draw, x0, 178, "OPEN-SOURCE GPU PLASMA ENGINE  ·  v1.1", CYAN, alpha=p_t * fade, font_size=26)
    draw_text(draw, (x0, 260 + int((1 - p_t) * 34)), "GraPHIC", get_font("heavy", 178), WHITE, alpha=p_t * fade, anchor="la")
    bar_w = int(780 * ease_out_cubic(seg_p(lt, 0.15, 0.90)))
    draw.rectangle([x0, 466, x0 + bar_w, 473], fill=(CYAN[0], CYAN[1], CYAN[2], int(245 * fade)))

    p_sub = ease_out_cubic(seg_p(lt, 0.45, 1.15))
    draw_text(draw, (x0, 508), "Graph-Captured Plasma Hybrid-Implicit Code", get_font("bold", 40), CYAN_BRIGHT, alpha=p_sub * fade, anchor="la")
    p_tag = ease_out_cubic(seg_p(lt, 0.95, 1.65))
    draw_text(draw, (x0, 584), "Fast enough to invent thrusters,", get_font("heavy", 40), WHITE, alpha=p_tag * fade, anchor="la")
    draw_text(draw, (x0, 636), "not just simulate them.", get_font("heavy", 40), AMBER_BRIGHT, alpha=p_tag * fade, anchor="la")

    p_b1 = ease_out_quint(seg_p(lt, 1.6, 2.2)) * fade
    p_b2 = ease_out_quint(seg_p(lt, 2.2, 2.8)) * fade
    draw_monolith(draw, (x0, 738, x0 + 400, 896), EMERALD, alpha=p_b1, radius=18)
    draw_text(draw, (x0 + 28, 760), "1,448", get_font("heavy", 62), EMERALD, alpha=p_b1, anchor="la")
    draw_text(draw, (x0 + 28, 836), "AUTOMATED TESTS", get_font("bold", 31), WHITE, alpha=p_b1, anchor="la")
    draw_monolith(draw, (x0 + 428, 738, x0 + 910, 896), AMBER, alpha=p_b2, radius=18)
    draw_text(draw, (x0 + 456, 760), "6 FAMILIES", get_font("heavy", 62), AMBER, alpha=p_b2, anchor="la")
    draw_text(draw, (x0 + 456, 836), "OF THRUSTER, ONE ENGINE", get_font("bold", 31), WHITE, alpha=p_b2, anchor="la")


def render_speed(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float) -> None:
    """14.0 – 24.0s: CHAPTER 1 — live Penning spoke + 3 billboard metric beats."""
    lt = t - 14.0
    p_in = ease_out_cubic(seg_p(lt, 0.0, 0.55))
    fade_out = 1.0 - ease_in_out_cubic(seg_p(lt, 9.55, 10.0))
    a_all = p_in * fade_out

    draw_chapter_label(draw, "CHAPTER 1  ·  THE ENGINE IS FAST", a_all)

    bx, by, bs = 88, 134, 720
    draw_monolith(draw, (bx - 16, by - 16, bx + bs + 16, by + bs + 132), VIOLET, alpha=a_all, radius=24)
    powis_frames = G["powis_frames"]
    pf_idx = int(G.get("lt_real", lt) * 15.0) % len(powis_frames)
    pf = powis_frames[pf_idx].convert("RGBA")
    if a_all < 0.99:
        pf.putalpha(Image.new("L", (bs, bs), int(255 * a_all)))
    canvas.alpha_composite(pf, (bx, by))
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw.rectangle([bx, by, bx + bs, by + bs], outline=(176, 140, 255, int(110 * a_all)), width=2)

    sim_us = 70.5 + (pf_idx / len(powis_frames)) * 27.5
    draw_accent_tag(draw, bx + 20, by + 20, f"LIVE GPU PIC  ·  t = {sim_us:5.1f} µs", VIOLET, alpha=a_all, font_size=27)
    draw_text(draw, (bx + 6, by + bs + 24), "Powis (2025) He-4 Penning Spoke", get_font("heavy", 34), WHITE, alpha=a_all, anchor="la")
    draw_text(draw, (bx + 6, by + bs + 72), "18.4M Particles  ·  43 kHz  ·  79% GPU SOL", get_font("bold", 31), LIGHT, alpha=a_all, anchor="la")

    beats = [
        (0.0, 3.35, CYAN, "SILICON-SPEED THROUGHPUT", "8.38 ps", "PER PARTICLE-STEP",
         "8× H100  ·  500 µs in 30.2 min", "1.96 hr on 1× A100   ·   1.17 hr on 1× H100", AMBER_BRIGHT),
        (3.35, 6.70, AMBER, "HEAD-TO-HEAD GPU BENCHMARK", "39× FASTER", "THAN WARPX ON H100",
         "1.10 hr vs 43.2 hr  (131M particles)", "5.09× vs PICASO-G on the same A100", CYAN_BRIGHT),
        (6.70, 10.0, EMERALD, "EXACT ENERGY CONSERVATION", "10^16×", "TIGHTER CONSERVATION",
         "ECsim-MG:  |ΔE / E0| ≤ 2.6e-12", "100,000 steps at Δx / λ_D = 30", EMERALD),
    ]
    rx = 900
    for idx, (b0, b1, col, eyebrow, hero, unit, line1, line2, l2_col) in enumerate(beats):
        if b0 <= lt < b1 or (idx == 2 and lt >= b0):
            u = seg_p(lt, b0, b1)
            ba = min(ease_out_quint(seg_p(u, 0.0, 0.16)), 1.0 - ease_in_out_cubic(seg_p(u, 0.88, 1.0))) * fade_out
            slide = int((1.0 - ease_out_quint(seg_p(u, 0.0, 0.22))) * 48)
            glow = "glow_cyan" if col == CYAN else ("glow_amber" if col == AMBER else "glow_emerald")
            paste_centered(canvas, G[glow], 1360, 480, opacity=0.45 * ba)
            draw = ImageDraw.Draw(canvas, "RGBA")
            draw_accent_tag(draw, rx, 195, f"0{idx + 1} / 03  ·  {eyebrow}", col, alpha=ba, font_size=29)
            if hero == "10^16×":
                f_big, f_sup = get_font("heavy", 176), get_font("heavy", 96)
                y_h = 285 + slide
                draw_text(draw, (rx, y_h), "10", f_big, col, alpha=ba, anchor="la")
                w10 = draw.textbbox((0, 0), "10", font=f_big)[2]
                draw_text(draw, (rx + w10 + 4, y_h - 14), "16", f_sup, col, alpha=ba, anchor="la")
                w16 = draw.textbbox((0, 0), "16", font=f_sup)[2]
                draw_text(draw, (rx + w10 + w16 + 10, y_h), "×", f_big, col, alpha=ba, anchor="la")
            else:
                f_sz = 172 if len(hero) <= 8 else 142
                draw_text(draw, (rx, 290 + slide), hero, get_font("heavy", f_sz), col, alpha=ba, anchor="la")
            draw_text(draw, (rx, 502 + slide // 2), unit, get_font("heavy", 48), WHITE, alpha=ba, anchor="la")
            rw = int(860 * ease_out_cubic(seg_p(u, 0.08, 0.32)))
            draw.rectangle([rx, 584, rx + rw, 590], fill=(col[0], col[1], col[2], int(230 * ba)))
            draw_text(draw, (rx, 632), line1, get_font("bold", 40), WHITE, alpha=ba, anchor="la")
            draw_text(draw, (rx, 704), line2, get_font("bold", 39), l2_col, alpha=ba, anchor="la")
            for j in range(3):
                jx, jy = rx + j * 88, 838
                if j == idx:
                    draw.rounded_rectangle([jx, jy, jx + 66, jy + 10], radius=4, fill=(col[0], col[1], col[2], int(245 * fade_out)))
                else:
                    draw.rounded_rectangle([jx, jy, jx + 36, jy + 10], radius=4, fill=(44, 58, 82, int(210 * fade_out)))
            break


def render_families(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float) -> None:
    """24.0 – 36.0s: CHAPTER 1 (cont.) — one engine, every thruster (6 full-bleed 3D cuts)."""
    lt = t - 24.0
    cuts = [
        (0.0, 2.0, "fb_spt100", "SPT-100 HALL", "1.81 km/s LIF MAE", "28.3 min on 1× H100  ·  True Permittivity & Xe Mass", CYAN),
        (2.0, 4.0, "fb_git", "NSTAR ION OPTICS", "40.61 km/s  (−0.25%)", "38.3 sec on H100  ·  0.000% Impingement", AMBER),
        (4.0, 6.0, "fb_nozzle", "MAGNETIC NOZZLE", "Mach 3.23  ·  +5.56°", "1.81 min  ·  div(B) = 9.2e-17  ·  Axial PCR", CYAN),
        (6.0, 8.0, "fb_espray", "ELECTROSPRAY P3M", "2,885 s Isp  ·  6.61× Plume", "67 sec  ·  GPU 3D Spatial-Hash P3M", VIOLET),
        (8.0, 10.0, "fb_spokes", "3D3V AZIMUTHAL SPOKES", "Emergent α_eff = 0.0153", "10.6 min  ·  Zero Prescribed Turbulence", EMERALD),
        (10.0, 12.0, "fb_brandt", "CUSPED-FIELD HEMPT", "Up to 15.7× Faster ECsim", "Cut-Cell Curved Walls  ·  DSMC + SEE", AMBER),
    ]
    for idx, (c0, c1, key, title, metric, proof, col) in enumerate(cuts):
        if c0 <= lt < c1 or (idx == len(cuts) - 1 and lt >= c0):
            u = seg_p(lt, c0, c1)
            fade = min(ease_out_cubic(seg_p(u, 0.0, 0.14)), 1.0 - ease_in_out_cubic(seg_p(u, 0.88, 1.0)))
            zoom = lerp(1.02, 1.15, u)
            pan_x = lerp(-36, 36, u) if idx % 2 == 0 else lerp(36, -36, u)
            pan_y = lerp(-12, 12, u)
            paste_fullbleed_rgb(canvas, G[key], zoom=zoom, pan_x=pan_x, pan_y=pan_y, opacity=fade)
            canvas.alpha_composite(G["left_scrim"])
            canvas.alpha_composite(G["bot_scrim"])
            draw = ImageDraw.Draw(canvas, "RGBA")

            p_txt = ease_out_quint(seg_p(u, 0.0, 0.28))
            slide = int((1.0 - p_txt) * 40)
            draw_chapter_label(draw, "CHAPTER 1  ·  ONE ENGINE, EVERY KIND OF THRUSTER", 1.0)
            draw_accent_tag(draw, 96, 112, f"FAMILY {idx + 1} OF 6", col, alpha=fade, font_size=30)
            draw_text(draw, (96, 610 + slide), title, get_font("heavy", 96), WHITE, alpha=fade, anchor="la")
            draw_text(draw, (96, 732 + slide // 2), metric, get_font("heavy", 62), col, alpha=fade, anchor="la")
            draw_text(draw, (96, 826), proof, get_font("bold", 42), LIGHT, alpha=fade, anchor="la")
            for j in range(6):
                jx, jy = 96 + j * 62, 940
                if j == idx:
                    draw.rounded_rectangle([jx, jy, jx + 48, jy + 10], radius=4, fill=(col[0], col[1], col[2], int(250 * fade)))
                else:
                    draw.rounded_rectangle([jx, jy, jx + 24, jy + 10], radius=4, fill=(52, 68, 94, int(210 * fade)))
            break


def render_pivot(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float) -> None:
    """36.0 – 44.0s: THE TURN — from simulating one thruster to inventing new ones."""
    lt = t - 36.0
    if lt < 3.6:
        fade = 1.0 - ease_in_out_cubic(seg_p(lt, 3.25, 3.6))
        p0 = ease_out_quint(seg_p(lt, 0.0, 0.5))
        p1 = ease_out_quint(seg_p(lt, 0.25, 0.85))
        p2 = ease_out_quint(seg_p(lt, 0.95, 1.5))
        p3 = ease_out_quint(seg_p(lt, 1.75, 2.3))
        paste_centered(canvas, G["glow_amber"], W // 2, 700, opacity=0.55 * p3 * fade)
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw_accent_tag(draw, W // 2, 214, "CHAPTER 2  ·  FROM SIMULATING TO INVENTING", AMBER, alpha=p0 * fade, font_size=30, centered=True)
        draw_text(draw, (W // 2, 420 + int((1 - p1) * 30)), "WHEN SIMULATION IS THIS FAST,",
                  get_font("heavy", 86), WHITE, alpha=p1 * fade, anchor="mm")
        draw_text(draw, (W // 2, 548 + int((1 - p2) * 24)), "you can stop studying one thruster at a time…",
                  get_font("bold", 54), LIGHT, alpha=p2 * fade, anchor="mm")
        draw_text(draw, (W // 2, 690 + int((1 - p3) * 30)), "…AND START INVENTING NEW ONES.",
                  get_font("heavy", 86), AMBER_BRIGHT, alpha=p3 * fade, anchor="mm")
        return

    # 39.6 .. 44.0: the 4-step discovery loop, then it docks as the HUD
    u_in = ease_out_quint(seg_p(lt, 3.6, 4.1))
    fly = ease_in_out_cubic(seg_p(lt, 7.25, 8.0))
    reveal = [ease_out_quint(seg_p(lt, 4.0 + 0.5 * i, 4.45 + 0.5 * i)) for i in range(4)]
    text_a = u_in * (1.0 - ease_in_out_cubic(seg_p(lt, 6.85, 7.25)))
    desc_a = text_a

    draw_accent_tag(draw, W // 2, 214, "HOW IT WORKS", AMBER, alpha=text_a, font_size=30, centered=True)
    draw_text(draw, (W // 2, 340), "A 4-STEP AI DISCOVERY LOOP", get_font("heavy", 84), WHITE, alpha=text_a, anchor="mm")

    cy = lerp(560, HUD_CY, fly)
    scale = lerp(1.25, HUD_SCALE, fly)
    draw_pipeline(draw, W // 2, cy, scale, active=(-1 if fly < 0.5 else 0), alpha=u_in,
                  reveal=reveal, desc_alpha=desc_a)

    p_case = ease_out_cubic(seg_p(lt, 5.4, 5.8)) * text_a
    draw_monolith(draw, (W // 2 - 760, 812, W // 2 + 760, 960), AMBER, alpha=p_case, radius=22)
    draw_text(draw, (W // 2, 856), "CASE STUDY:  a microsatellite cusped-field plasma thruster",
              get_font("heavy", 40), WHITE, alpha=p_case, anchor="mm")
    draw_text(draw, (W // 2, 914), "27 design knobs  ·  magnet shapes, wall geometry & material, voltage",
              get_font("bold", 32), LIGHT, alpha=p_case, anchor="mm")


def render_simulate(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float) -> None:
    """44.0 – 50.0s: STEP 1 SIMULATE — real H100 plasma movies become training data."""
    lt = t - 44.0
    p_in = ease_out_cubic(seg_p(lt, 0.0, 0.50))
    shrink = ease_in_out_cubic(seg_p(lt, 5.3, 6.0))
    txt_a = p_in * (1.0 - ease_in_out_cubic(seg_p(lt, 5.1, 5.45)))
    a = p_in

    second_half = lt >= 3.0
    sub_u = seg_p(lt, 3.0 if second_half else 0.0, 6.0 if second_half else 3.0)
    f_idx = min(149, int(sub_u * 149))
    if not second_half:
        left_im, right_im = G["dens_163"][f_idx], G["pot_163"][f_idx]
        lbl_l, lbl_r = "ELECTRON DENSITY", "ELECTRIC POTENTIAL"
        design_tag = "DESIGN #163"
    else:
        left_im, right_im = G["dens_130"][f_idx], G["vel_130"][f_idx]
        lbl_l, lbl_r = "ELECTRON DENSITY", "ION EXHAUST VELOCITY"
        design_tag = "DESIGN #130"

    draw_headline(draw, "Run true physics on thousands of thruster designs.", txt_a)

    pw, ph = 860, 580
    lx0, rx0, py0 = 84, 976, 206
    # Panels shrink toward the LEARN input stack (continuity into the next step)
    tgt = LEARN_CARDS
    boxes = []
    for k, (x0, y0) in enumerate([(lx0, py0), (rx0, py0)]):
        tx, ty = tgt[k]
        bx0 = lerp(x0, tx, shrink)
        by0 = lerp(y0, ty, shrink)
        bw = lerp(pw, LEARN_CARD_W, shrink)
        bh = lerp(ph, LEARN_CARD_H, shrink)
        boxes.append((int(bx0), int(by0), int(bw), int(bh)))

    for (bx0, by0, bw, bh), col in zip(boxes, [AMBER, CYAN]):
        draw_monolith(draw, (bx0 - 12, by0 - 12, bx0 + bw + 12, by0 + bh + 12), col, alpha=a, radius=20)
    for (bx0, by0, bw, bh), im in zip(boxes, [left_im, right_im]):
        rgba = (im if (bw, bh) == (pw, ph) else im.resize((bw, bh), Image.Resampling.BILINEAR)).convert("RGBA")
        if a < 0.99:
            rgba.putalpha(Image.new("L", (bw, bh), int(255 * a)))
        canvas.alpha_composite(rgba, (bx0, by0))
    draw = ImageDraw.Draw(canvas, "RGBA")

    draw_accent_tag(draw, lx0 + 18, py0 + 18, f"{design_tag}  ·  {lbl_l}  ·  t = {sub_u * 14.4:4.1f} µs", AMBER, alpha=txt_a, font_size=26)
    draw_accent_tag(draw, rx0 + 18, py0 + 18, f"{design_tag}  ·  {lbl_r}", CYAN, alpha=txt_a, font_size=26)

    stats = [
        (f"{int(10000 * ease_out_quint(seg_p(lt, 0.15, 1.5))):,}", "QUICK SCREENING RUNS", "100% ran clean on H100s", CYAN, 0.15),
        (f"{int(1926 * ease_out_quint(seg_p(lt, 0.65, 2.0))):,}", "FULL-LENGTH PLASMA MOVIES", "300 – 700 V, every field saved", AMBER, 0.65),
        ("27", "DESIGN KNOBS VARIED", "magnets · walls · material · voltage", EMERALD, 1.15),
    ]
    kw, kgap = 562, 33
    ky0, ky1 = 820, 1010
    for idx, (val, lbl, sub, col, delay) in enumerate(stats):
        pk = ease_out_quint(seg_p(lt, delay, delay + 0.55)) * txt_a
        kx0 = 84 + idx * (kw + kgap)
        draw_monolith(draw, (kx0, ky0, kx0 + kw, ky1), col, alpha=pk, radius=20)
        draw_text(draw, (kx0 + 32, ky0 + 18), val, get_font("heavy", 76), col, alpha=pk, anchor="la")
        draw_text(draw, (kx0 + 32, ky0 + 108), lbl, fit_font(draw, lbl, "heavy", 34, kw - 56), WHITE, alpha=pk, anchor="la")
        draw_text(draw, (kx0 + 32, ky0 + 150), sub, fit_font(draw, sub, "bold", 31, kw - 56), LIGHT, alpha=pk, anchor="la")


def _draw_learn_stack(canvas: Image.Image, lt: float, a: float, n_cards: int) -> None:
    f_idx = (149 + int(lt * 0.35 * 149)) % 150
    ims = [G["dens_130"][f_idx], G["vel_130"][f_idx], G["pot_163"][f_idx]]
    draw = ImageDraw.Draw(canvas, "RGBA")
    for k in range(n_cards):
        ca = a if k < 2 else a * ease_out_cubic(seg_p(lt, 0.15, 0.6))
        if ca <= 0.01:
            continue
        x0, y0 = LEARN_CARDS[k]
        col = [AMBER, CYAN, VIOLET][k]
        draw_monolith(draw, (x0 - 12, y0 - 12, x0 + LEARN_CARD_W + 12, y0 + LEARN_CARD_H + 12), col, alpha=ca, radius=18, fill_alpha=235)
        rgba = ims[k].resize((LEARN_CARD_W, LEARN_CARD_H), Image.Resampling.BILINEAR).convert("RGBA")
        if ca < 0.99:
            rgba.putalpha(Image.new("L", (LEARN_CARD_W, LEARN_CARD_H), int(255 * ca)))
        canvas.alpha_composite(rgba, (x0, y0))
        draw = ImageDraw.Draw(canvas, "RGBA")


def render_learn(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float) -> None:
    """50.0 – 58.0s: STEP 2 LEARN — simulations in, an instant physics predictor out."""
    lt = t - 50.0
    if lt < 4.4:
        a = 1.0 - ease_in_out_cubic(seg_p(lt, 4.05, 4.4))
        rt = G.get("lt_real", lt)
        p_head = ease_out_quint(seg_p(lt, 0.0, 0.5))
        draw_headline(draw, "Teach an AI to predict what the physics will do.", p_head * a)

        # (1) INPUT: the stack of real simulations
        _draw_learn_stack(canvas, lt, a, 3)
        draw = ImageDraw.Draw(canvas, "RGBA")
        p_l1 = ease_out_cubic(seg_p(lt, 0.3, 0.8)) * a
        draw_text(draw, (100, 640), "IN:  1,926 SIMULATIONS", get_font("heavy", 36), AMBER_BRIGHT, alpha=p_l1, anchor="la")
        draw_text(draw, (100, 690), "full plasma fields for every design", get_font("bold", 31), LIGHT, alpha=p_l1, anchor="la")

        # (2) Data streaming into the network
        nodes = G["nn_nodes"]
        p_nn = ease_out_cubic(seg_p(lt, 0.4, 1.0)) * a
        stream_a = ease_out_cubic(seg_p(lt, 0.5, 0.9)) * a
        rng = np.random.default_rng(5)
        src_x = LEARN_CARDS[2][0] + LEARN_CARD_W + 16
        for k in range(16):
            ph0 = rng.random()
            sy = LEARN_CARDS[0][1] + 40 + rng.random() * (LEARN_CARDS[2][1] + LEARN_CARD_H - LEARN_CARDS[0][1] - 80)
            tx, ty = nodes[0][k % len(nodes[0])]
            u = (rt * 0.9 + ph0) % 1.0
            px = lerp(src_x, tx - 14, u)
            py = lerp(sy, ty, ease_in_out_cubic(u))
            rr = 5
            draw.ellipse([px - rr, py - rr, px + rr, py + rr], fill=(AMBER_BRIGHT[0], AMBER_BRIGHT[1], AMBER_BRIGHT[2], int(220 * stream_a * math.sin(math.pi * u))))

        # (3) Neural network with travelling activation pulse
        phase = (rt * 1.25) % 1.0
        for li in range(3):
            pulse = math.exp(-((phase - (li + 0.5) / 3.0) ** 2) / 0.012)
            for (x0, y0) in nodes[li]:
                for (x1, y1) in nodes[li + 1]:
                    ea = (55 + 160 * pulse) * p_nn
                    c = EMERALD if pulse > 0.3 else (70, 110, 120)
                    draw.line([(x0, y0), (x1, y1)], fill=(c[0], c[1], c[2], int(ea)), width=2)
        for li, layer in enumerate(nodes):
            pulse = math.exp(-((phase - li / 3.0) ** 2) / 0.012)
            for (x0, y0) in layer:
                r = 11
                fill_c = tuple(int(lerp(c0, c1, pulse)) for c0, c1 in zip((18, 60, 52), EMERALD))
                draw.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=(*fill_c, int(255 * p_nn)),
                             outline=(EMERALD[0], EMERALD[1], EMERALD[2], int(230 * p_nn)), width=2)
        nn_cx = (nodes[0][0][0] + nodes[-1][0][0]) // 2
        draw_text(draw, (nn_cx, 640), "AI MODEL", get_font("heavy", 36), EMERALD, alpha=p_nn, anchor="ma")
        draw_text(draw, (nn_cx, 690), "5 neural networks + physics laws", get_font("bold", 31), LIGHT, alpha=p_nn, anchor="ma")

        # (4) OUTPUT: predicted performance
        outs = ["THRUST", "DISCHARGE CURRENT", "PLUME ANGLE", "WALL EROSION"]
        ox0, ox1 = 1290, 1830
        for k, name in enumerate(outs):
            po = ease_out_quint(seg_p(lt, 1.0 + 0.3 * k, 1.45 + 0.3 * k)) * a
            oy = 262 + k * 80
            draw_monolith(draw, (ox0, oy, ox1, oy + 62), EMERALD, alpha=po, radius=16, fill_alpha=225)
            draw.ellipse([ox0 + 22, oy + 22, ox0 + 40, oy + 40], fill=(EMERALD[0], EMERALD[1], EMERALD[2], int(255 * po)))
            draw_text(draw, (ox0 + 60, oy + 32), name, get_font("heavy", 30), WHITE, alpha=po, anchor="lm")
            # output stream
            lx, ly = nodes[-1][min(k + (k > 1), len(nodes[-1]) - 1)]
            uu = (rt * 1.1 + k * 0.23) % 1.0
            px, py = lerp(lx + 14, ox0 - 10, uu), lerp(ly, oy + 31, uu)
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(EMERALD[0], EMERALD[1], EMERALD[2], int(220 * po * math.sin(math.pi * uu))))
        p_out = ease_out_cubic(seg_p(lt, 2.1, 2.6)) * a
        draw_text(draw, (ox0, 640), "OUT:  ~1 MILLISECOND", get_font("heavy", 36), CYAN_BRIGHT, alpha=p_out, anchor="la")
        draw_text(draw, (ox0, 690), "no simulation needed", get_font("bold", 31), LIGHT, alpha=p_out, anchor="la")

        # Plain-English takeaway
        p_take = ease_out_quint(seg_p(lt, 2.6, 3.1)) * a
        draw_monolith(draw, (180, 790, W - 180, 960), EMERALD, alpha=p_take, radius=24)
        draw_text(draw, (W // 2, 850), "The simulations are the textbook.", get_font("heavy", 50), WHITE, alpha=p_take, anchor="mm")
        draw_text(draw, (W // 2, 914), "The AI is the student.", get_font("heavy", 50), EMERALD, alpha=p_take, anchor="mm")
        return

    # 54.4 .. 58.0: the exam — held-out accuracy
    slt = lt - 4.4
    p_in = ease_out_quint(seg_p(slt, 0.0, 0.5))
    fade_out = 1.0 - ease_in_out_cubic(seg_p(slt, 3.25, 3.6))
    a = p_in * fade_out
    draw_headline(draw, "Then quiz it on simulations it has never seen.", a)

    cards = [
        ("0.909", "PLUME ANGLE", "median error just ±1.8°", 0.909, CYAN, 0.25),
        ("0.878", "WALL LIFETIME", "median error ±0.45 khr", 0.878, EMERALD, 0.55),
        ("1.8M×", "FASTER", "1.6 ms vs. 49.2 min of GPU physics", 0.0, AMBER, 0.85),
    ]
    cw, cgap = 550, 39
    cy0, cy1 = 236, 700
    for idx, (big, title, sub, frac, col, delay) in enumerate(cards):
        pk = ease_out_quint(seg_p(slt, delay, delay + 0.5)) * fade_out
        slide = int((1.0 - ease_out_quint(seg_p(slt, delay, delay + 0.5))) * 44)
        cx0 = 96 + idx * (cw + cgap)
        draw_monolith(draw, (cx0, cy0 + slide, cx0 + cw, cy1 + slide), col, alpha=pk, radius=24)
        if idx < 2:
            draw_text(draw, (cx0 + 42, cy0 + 46 + slide), "ACCURACY  R²", get_font("mono_bold", 24), col, alpha=pk, anchor="la")
        else:
            draw_text(draw, (cx0 + 42, cy0 + 46 + slide), "SPEED", get_font("mono_bold", 24), col, alpha=pk, anchor="la")
        draw_text(draw, (cx0 + 42, cy0 + 88 + slide), big, get_font("heavy", 124), col, alpha=pk, anchor="la")
        bar_u = ease_out_cubic(seg_p(slt, delay + 0.15, delay + 0.95))
        if frac > 0.0:
            draw.rounded_rectangle([cx0 + 42, cy0 + 268 + slide, cx0 + cw - 42, cy0 + 282 + slide], radius=6, fill=(26, 38, 58, int(230 * pk)))
        bw = int((cw - 84) * frac * bar_u)
        if bw > 12:
            draw.rounded_rectangle([cx0 + 42, cy0 + 268 + slide, cx0 + 42 + bw, cy0 + 282 + slide], radius=6, fill=(col[0], col[1], col[2], int(245 * pk)))
        draw_text(draw, (cx0 + 42, cy0 + 318 + slide), title, get_font("heavy", 40), WHITE, alpha=pk, anchor="la")
        draw_text(draw, (cx0 + 42, cy0 + 378 + slide), sub, get_font("bold", 29), LIGHT, alpha=pk, anchor="la")

    p_note = ease_out_cubic(seg_p(slt, 1.2, 1.6)) * fade_out
    draw_text(draw, (W // 2, 766), "R² = 1.0 would be a perfect score", get_font("bold", 32), LIGHT, alpha=p_note, anchor="mm")
    p_next = ease_out_quint(seg_p(slt, 1.7, 2.2)) * fade_out
    draw_text(draw, (W // 2, 880), "Now it's fast enough to explore a whole design space.",
              get_font("heavy", 52), AMBER_BRIGHT, alpha=p_next, anchor="mm")


def render_discover(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float) -> None:
    """58.0 – 64.0s: STEP 3 DISCOVER — AI screens 8,192 never-simulated designs."""
    lt = t - 58.0
    if lt < 4.2:
        p_in = ease_out_cubic(seg_p(lt, 0.0, 0.4))
        fade = 1.0 - ease_in_out_cubic(seg_p(lt, 3.9, 4.2))
        a = p_in * fade
        draw_headline(draw, "Let the AI search 8,192 designs nobody has ever simulated.", a)

        prog = ease_in_out_cubic(seg_p(lt, 0.3, 2.6))
        fin_p = ease_out_cubic(seg_p(lt, 2.6, 3.2))
        key, norm, fin = G["disc_key"], G["disc_norm"], G["disc_fin"]
        ev = key < prog
        flash = np.clip(1.0 - (prog - key) / 0.035, 0.0, 1.0) * ev

        rgb = np.empty((DISC_ROWS, DISC_COLS, 3), dtype=np.float32)
        rgb[...] = (34.0, 46.0, 68.0)
        alpha = np.full((DISC_ROWS, DISC_COLS), 95.0, dtype=np.float32)
        lo = np.array([52.0, 76.0, 118.0], dtype=np.float32)
        hi = np.array(CYAN, dtype=np.float32)
        ev_rgb = lo[None, None, :] + (hi - lo)[None, None, :] * norm[..., None]
        rgb = np.where(ev[..., None], ev_rgb, rgb)
        alpha = np.where(ev, 120.0 + 135.0 * norm, alpha)
        rgb = rgb + (255.0 - rgb) * flash[..., None]
        alpha = np.maximum(alpha, 255.0 * flash)
        if fin_p > 0.0:
            alpha = np.where(fin, alpha, alpha * (1.0 - 0.68 * fin_p))
            amber = np.array(AMBER_BRIGHT, dtype=np.float32)
            rgb = np.where(fin[..., None], rgb + (amber - rgb) * fin_p, rgb)
            alpha = np.where(fin, alpha + (255.0 - alpha) * fin_p, alpha)
        alpha = alpha * a
        big_rgb = np.repeat(np.repeat(rgb, DISC_CELL, axis=0), DISC_CELL, axis=1)
        big_a = np.repeat(np.repeat(alpha, DISC_CELL, axis=0), DISC_CELL, axis=1) * G["disc_mask"]
        layer = np.dstack([big_rgb, big_a]).clip(0, 255).astype(np.uint8)
        canvas.alpha_composite(Image.fromarray(layer, mode="RGBA"), (DISC_X0, DISC_Y0))
        draw = ImageDraw.Draw(canvas, "RGBA")

        # Sweep scan line
        if 0.0 < prog < 1.0:
            sx = DISC_X0 + int(prog * DISC_COLS * DISC_CELL)
            draw.line([(sx, DISC_Y0 - 10), (sx, DISC_Y0 + DISC_ROWS * DISC_CELL + 10)], fill=(VIOLET[0], VIOLET[1], VIOLET[2], int(200 * a)), width=3)

        if fin_p > 0.0:
            pulse = 0.5 + 0.5 * math.sin(lt * 9.0)
            for (r, c) in G["disc_fin_rc"]:
                cx = DISC_X0 + c * DISC_CELL + DISC_CELL // 2
                cy = DISC_Y0 + r * DISC_CELL + DISC_CELL // 2
                rad = 9 + 3 * pulse + int(10 * (1.0 - fin_p))
                draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(AMBER[0], AMBER[1], AMBER[2], int(235 * fin_p * a)), width=3)

        n = int(ev.sum())
        if fin_p < 0.5:
            ca = a * (1.0 - fin_p * 2.0)
            draw_text(draw, (W // 2, 916), f"{n:,}  DESIGNS SCREENED", get_font("heavy", 62), WHITE, alpha=ca, anchor="mm")
            draw_text(draw, (W // 2, 984), "7 min on one laptop  ·  true physics: ~9 months on one GPU", get_font("bold", 36), CYAN_BRIGHT, alpha=ca, anchor="mm")
        else:
            ca = a * (fin_p - 0.5) * 2.0
            draw_text(draw, (W // 2, 916), "21 FINALISTS SHORTLISTED", get_font("heavy", 62), AMBER_BRIGHT, alpha=ca, anchor="mm")
            draw_text(draw, (W // 2, 984), "the AI's best bets for efficiency, plume and lifetime", get_font("bold", 36), LIGHT, alpha=ca, anchor="mm")
        return

    # 62.2 .. 64.0: the breath — the moment of truth
    u = seg_p(lt, 4.2, 6.0)
    p = ease_out_quint(seg_p(u, 0.0, 0.25))
    fade = 1.0 - ease_in_out_cubic(seg_p(u, 0.88, 1.0))
    paste_centered(canvas, G["flare_amber"], W // 2, 540, opacity=0.40 * u * fade)
    draw = ImageDraw.Draw(canvas, "RGBA")
    draw_text(draw, (W // 2, 380), "THE MOMENT OF TRUTH", get_font("mono_bold", 38), AMBER, alpha=p * fade, anchor="mm")
    draw_text(draw, (W // 2, 516), "RUN THE AI'S PICKS IN TRUE PHYSICS.",
              get_font("heavy", int(80 + 8 * u)), WHITE, alpha=p * fade, anchor="mm")
    draw_text(draw, (W // 2, 646), "Predictions locked in before a single run.",
              get_font("bold", 46), CYAN_BRIGHT, alpha=ease_out_cubic(seg_p(u, 0.22, 0.55)) * fade, anchor="mm")


def render_verify(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float) -> None:
    """64.0 – 72.0s: STEP 4 VERIFY — the blind GPU-physics verdict on the AI's champion."""
    lt = t - 64.0
    p_in = ease_out_cubic(seg_p(lt, 0.0, 0.65))
    fade_out = 1.0 - ease_in_out_cubic(seg_p(lt, 7.55, 8.0))
    a = p_in * fade_out
    beat_pulse = math.exp(-((t % 0.5) * 7.5))

    paste_centered(canvas, G["glow_cyan"], 470, 600, opacity=(0.90 + 0.25 * beat_pulse) * a)
    paste_centered(canvas, G["glow_amber"], 590, 550, opacity=0.35 * a)
    zoom = lerp(0.98, 1.14, lt / 8.0)
    paste_scaled_rgba(canvas, G["hero_v3p05_keyed"], cx=480 + 20 * (lt / 8.0), cy=610, zoom=zoom, opacity=a)
    draw = ImageDraw.Draw(canvas, "RGBA")

    rx, rx1 = 960, 1836
    if lt < 4.0:
        b_fade = 1.0 - ease_in_out_cubic(seg_p(lt, 3.65, 4.0))
        ba = a * b_fade
        draw_headline(draw, "The verdict: an AI-picked design sets a new record.", ba)

        draw_accent_tag(draw, rx, 206, "BLIND VERDICT  ·  FULL H100 PIC RUN", AMBER, alpha=ba, font_size=28)
        draw_text(draw, (rx, 262), "cv2_v3p_05", get_font("heavy", 92), WHITE, alpha=ba, anchor="la")

        pr = ease_out_quint(seg_p(lt, 0.35, 0.9)) * b_fade
        draw_monolith(draw, (rx, 384, rx1, 540), AMBER, alpha=pr, radius=20)
        draw_text(draw, (rx + 32, 462), "48.4%", get_font("heavy", 96), AMBER_BRIGHT, alpha=pr, anchor="lm")
        tx = rx + 32 + int(draw.textlength("48.4%", font=get_font("heavy", 96))) + 36
        draw_text(draw, (tx, 414), "NEW EFFICIENCY RECORD", fit_font(draw, "NEW EFFICIENCY RECORD", "heavy", 36, rx1 - tx - 24), WHITE, alpha=pr, anchor="la")
        draw_text(draw, (tx, 468), "beats 44.8% — using 100 V less", fit_font(draw, "beats 44.8% — using 100 V less", "bold", 28, rx1 - tx - 24), LIGHT, alpha=pr, anchor="la")

        ph_ = ease_out_cubic(seg_p(lt, 0.9, 1.3)) * b_fade
        c_pred, c_meas = rx + 455, rx + 680
        draw_text(draw, (c_pred, 590), "AI PREDICTED", get_font("mono_bold", 28), LIGHT, alpha=ph_, anchor="mm")
        draw_text(draw, (c_meas, 590), "MEASURED", get_font("mono_bold", 28), EMERALD, alpha=ph_, anchor="mm")
        rows = [
            ("PLUME ANGLE", "43.2°", "42.2°", CYAN, 1.0),
            ("WALL LIFETIME", "100 khr", "94.0 khr", EMERALD, 1.45),
        ]
        for idx, (lbl, pred, meas, col, delay) in enumerate(rows):
            prr = ease_out_quint(seg_p(lt, delay, delay + 0.5)) * b_fade
            sl = int((1.0 - ease_out_quint(seg_p(lt, delay, delay + 0.5))) * 50)
            y0 = 622 + idx * 122
            draw_monolith(draw, (rx + sl, y0, rx1 + sl, y0 + 104), col, alpha=prr, radius=18)
            draw_text(draw, (rx + 32 + sl, y0 + 52), lbl, get_font("heavy", 32), WHITE, alpha=prr, anchor="lm")
            draw_text(draw, (c_pred + sl, y0 + 52), pred, get_font("heavy", 46), LIGHT, alpha=prr, anchor="mm")
            draw_text(draw, (c_meas + sl, y0 + 52), meas, get_font("heavy", 46), EMERALD, alpha=prr, anchor="mm")
            draw_check(draw, rx1 - 44 + sl, y0 + 52, 34, EMERALD, prr)
        p_f = ease_out_cubic(seg_p(lt, 2.1, 2.5)) * b_fade
        draw_text(draw, (rx, 900), "The AI called it — within a degree and 6%.", get_font("heavy", 36), CYAN_BRIGHT, alpha=p_f, anchor="la")
        return

    slt = lt - 4.0
    p_in_b = ease_out_quint(seg_p(slt, 0.0, 0.50))
    ba = p_in_b * fade_out
    draw_headline(draw, "And it holds up across its whole throttle range.", ba)
    draw_accent_tag(draw, rx, 206, "400 – 700 V  ·  4 / 4 RUNS CLEAN", CYAN, alpha=ba, font_size=28)
    draw_text(draw, (rx, 258), "PEAK 2,993 s Isp", get_font("heavy", 84), AMBER_BRIGHT, alpha=ba, anchor="la")
    draw_text(draw, (rx, 368), "42.4% efficiency  ·  12.9 mN thrust at 700 V", get_font("bold", 32), EMERALD, alpha=ba, anchor="la")

    tx0, ty0, tx1, ty1 = rx, 430, rx1, 1004
    draw_monolith(draw, (tx0, ty0, tx1, ty1), CYAN, alpha=ba, radius=24)
    pts_data = [(400, 2445, "40.8% η"), (500, 1791, "24.6% η"), (600, 2563, "38.6% η"), (700, 2993, "42.4% η")]
    gx0, gx1 = tx0 + 150, tx1 - 80
    gy0, gy1 = ty0 + 120, ty1 - 96
    for isp_g in [1500, 2000, 2500, 3000]:
        gy = int(gy1 - ((isp_g - 1400) / 1800.0) * (gy1 - gy0))
        draw.line([(gx0 - 30, gy), (gx1 + 15, gy)], fill=(36, 48, 70, int(220 * ba)), width=2)
        draw_text(draw, (gx0 - 44, gy), f"{isp_g}s", get_font("mono_bold", 27), LIGHT, alpha=ba, anchor="rm", shadow=False)
    pxs = [int(gx0 + (i / 3.0) * (gx1 - gx0)) for i in range(4)]
    pys = [int(gy1 - ((p[1] - 1400) / 1800.0) * (gy1 - gy0)) for p in pts_data]
    prog = ease_out_cubic(seg_p(slt, 0.25, 2.0))
    seg_f = prog * 3.0
    poly_pts: list[tuple[int, int]] = [(pxs[0], pys[0])]
    for i in range(3):
        if seg_f > i:
            frac = min(1.0, seg_f - i)
            poly_pts.append((int(pxs[i] + (pxs[i + 1] - pxs[i]) * frac), int(pys[i] + (pys[i + 1] - pys[i]) * frac)))
    if len(poly_pts) >= 2:
        area = [(poly_pts[0][0], gy1)] + poly_pts + [(poly_pts[-1][0], gy1)]
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ImageDraw.Draw(ov).polygon(area, fill=(CYAN[0], CYAN[1], CYAN[2], int(52 * ba)))
        canvas.alpha_composite(ov)
        draw = ImageDraw.Draw(canvas, "RGBA")
        draw.line(poly_pts, fill=(CYAN[0], CYAN[1], CYAN[2], int(250 * ba)), width=7, joint="curve")
    for i, (volt, isp, eta_s) in enumerate(pts_data):
        pn = ease_out_quint(seg_p(seg_f, i - 0.12, i + 0.18)) * ba
        cx, cy = pxs[i], pys[i]
        r_outer = 17 if i == 3 else 13
        draw.ellipse([cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer], fill=(AMBER[0], AMBER[1], AMBER[2], int(255 * pn)), outline=(255, 255, 255, int(255 * pn)), width=3)
        draw_text(draw, (cx, gy1 + 46), f"{volt} V", get_font("mono_bold", 30), WHITE, alpha=ba, anchor="mm", shadow=False)
        lbl_y = cy - 6 if i == 1 else cy - 80  # valley point: label beside the dip, clear of the axis
        cx = cx + 34 if i == 0 else (cx + 118 if i == 1 else cx)
        draw_text(draw, (cx, lbl_y), f"{isp:,} s", get_font("heavy", 34 if i == 3 else 30), AMBER_BRIGHT if i == 3 else WHITE, alpha=pn, anchor="mm")
        draw_text(draw, (cx, lbl_y + 38), eta_s, get_font("mono_bold", 28), CYAN_BRIGHT if i < 3 else EMERALD, alpha=pn, anchor="mm")

    p_3d = ease_out_quint(seg_p(slt, 1.6, 2.1)) * fade_out
    draw_monolith(draw, (84, 930, 880, 1010), EMERALD, alpha=p_3d, radius=18, fill_alpha=225)
    draw_check(draw, 128, 970, 34, EMERALD, p_3d)
    draw_text(draw, (164, 970), "3 / 3 full-3D turbulence checks passed", get_font("heavy", 32), WHITE, alpha=p_3d, anchor="lm")


def render_outro(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float) -> None:
    """72.0 – 78.0s: RECAP + OPEN-SOURCE CALL TO ACTION."""
    lt = t - 72.0
    p_in = ease_out_quint(seg_p(lt, 0.0, 0.80))
    fade_end = 1.0 - ease_in_out_cubic(seg_p(lt, 5.15, 5.98))
    a = p_in * fade_end

    paste_centered(canvas, G["flare_cyan"], W // 2, 400, opacity=0.48 * a)
    draw = ImageDraw.Draw(canvas, "RGBA")

    draw_pipeline(draw, W // 2, 104, HUD_SCALE, active=4, alpha=a)
    draw_text(draw, (W // 2, 340), "GraPHIC", get_font("heavy", 180), WHITE, alpha=a, anchor="mm")
    hw = int(1200 * ease_out_cubic(seg_p(lt, 0.15, 1.05)))
    draw.rectangle([W // 2 - hw // 2, 452, W // 2 + hw // 2, 458], fill=(CYAN[0], CYAN[1], CYAN[2], int(235 * a)))
    draw_text(draw, (W // 2, 522), "Plasma physics fast enough to invent with.",
              get_font("heavy", 52), WHITE, alpha=ease_out_cubic(seg_p(lt, 0.45, 1.05)) * fade_end, anchor="mm")

    p_cmd = ease_out_quint(seg_p(lt, 0.85, 1.50)) * fade_end
    bx0, by0, bx1, by1 = W // 2 - 430, 610, W // 2 + 430, 720
    draw_monolith(draw, (bx0, by0, bx1, by1), EMERALD, alpha=p_cmd, radius=22, fill_alpha=225)
    draw_text(draw, (W // 2, (by0 + by1) // 2), "$  pip install graphic-pic", get_font("mono_bold", 44), EMERALD, alpha=p_cmd, anchor="mm")

    p_meta = ease_out_cubic(seg_p(lt, 1.35, 2.05)) * fade_end
    draw_text(draw, (W // 2, 806), "github.com/terrorproforma/GraPHIC", get_font("mono_bold", 36), CYAN_BRIGHT, alpha=p_meta, anchor="mm")
    draw_text(draw, (W // 2, 872), "Open source  ·  MIT license  ·  2 papers  ·  1,926 open PIC episodes",
              get_font("bold", 35), LIGHT, alpha=p_meta, anchor="mm")


def render_scorecard(canvas: Image.Image, draw: ImageDraw.ImageDraw, t: float) -> None:
    """100.0 – 106.0s: THE SCORECARD — every headline achievement on one screen."""
    lt = t - 100.0
    p_in = ease_out_quint(seg_p(lt, 0.0, 0.5))
    fade = 1.0 - ease_in_out_cubic(seg_p(lt, 5.6, 6.0))
    a = p_in * fade
    draw_accent_tag(draw, W // 2, 70, "THE SCORECARD", AMBER, alpha=a, font_size=30, centered=True)
    draw_headline(draw, "What one open-source GPU engine delivered.", a, y=176, size=60)

    tiles = [
        ("39×", "FASTER THAN WARPX", "1.1 hr vs 43.2 hr on an H100", CYAN),
        ("6", "THRUSTER FAMILIES", "one engine, no fake constants", AMBER),
        ("1,448", "AUTOMATED TESTS", "CPU + GPU verification suite", VIOLET),
        ("1.8M×", "FASTER AI PREDICTIONS", "vs. a full GPU physics run", EMERALD),
        ("48.4%", "RECORD EFFICIENCY", "AI-designed, physics-verified", AMBER),
        ("1,926", "OPEN SIMULATIONS", "full plasma movies, free to use", CYAN),
    ]
    tw, th, gx, gy = 540, 330, 42, 40
    x_start = (W - (3 * tw + 2 * gx)) // 2
    y_start = 262
    for k, (big, title, sub, col) in enumerate(tiles):
        r, c = divmod(k, 3)
        pk = ease_out_quint(seg_p(lt, 0.35 + 0.22 * k, 0.85 + 0.22 * k)) * fade
        sl = int((1.0 - ease_out_quint(seg_p(lt, 0.35 + 0.22 * k, 0.85 + 0.22 * k))) * 40)
        x0 = x_start + c * (tw + gx)
        y0 = y_start + r * (th + gy) + sl
        draw_monolith(draw, (x0, y0, x0 + tw, y0 + th), col, alpha=pk, radius=24)
        draw_text(draw, (x0 + 40, y0 + 30), big, fit_font(draw, big, "heavy", 128, tw - 80), col, alpha=pk, anchor="la")
        draw_text(draw, (x0 + 40, y0 + 196), title, fit_font(draw, title, "heavy", 38, tw - 80), WHITE, alpha=pk, anchor="la")
        draw_text(draw, (x0 + 40, y0 + 254), sub, fit_font(draw, sub, "bold", 31, tw - 80), LIGHT, alpha=pk, anchor="la")


SCENE_RENDERERS = {
    "cold": render_cold,
    "title": render_title,
    "speed": render_speed,
    "families": render_families,
    "pivot": render_pivot,
    "simulate": render_simulate,
    "learn": render_learn,
    "discover": render_discover,
    "verify": render_verify,
    "scorecard": render_scorecard,
    "outro": render_outro,
}


# ---------------------------------------------------------------------------
# Master Frame Composer
# ---------------------------------------------------------------------------
def timeline_at(t: float) -> tuple[float, float, str, list[tuple[float, float]]]:
    for seg in TIMELINE:
        if seg[0] <= t < seg[1]:
            return seg
    return TIMELINE[-1]


def warp_time(knots: list[tuple[float, float]], t: float) -> float:
    """Map output-video time to the scene clock via piecewise-linear knots."""
    if t <= knots[0][0]:
        return knots[0][1]
    for (n0, o0), (n1, o1) in zip(knots, knots[1:]):
        if t <= n1:
            return o0 + (o1 - o0) * (t - n0) / (n1 - n0)
    return knots[-1][1]


def render_frame_pil(frame_idx: int) -> Image.Image:
    t_out = frame_idx / FPS
    seg_t0, _seg_t1, scene, knots = timeline_at(t_out)
    t = warp_time(knots, t_out)  # scene clock
    G["lt_real"] = t_out - seg_t0  # real seconds into this segment (for looping motion)

    canvas = Image.new("RGBA", (W, H), (*BG_DARK, 255))
    if scene != "families":
        draw_deep_atmosphere(canvas, t_out, scene)
    draw = ImageDraw.Draw(canvas, "RGBA")
    SCENE_RENDERERS[scene](canvas, draw, t)

    # Persistent 4-step loop HUD through Chapter 2 (docked at top after the pivot)
    if scene in ("simulate", "learn", "discover", "verify") and STEP_TIMES[0] <= t < STEP_TIMES[4]:
        draw = ImageDraw.Draw(canvas, "RGBA")
        step = pipeline_step_at(t)
        since = t - STEP_TIMES[step]
        flash = math.exp(-since * 3.0) if step > 0 else 0.0
        hud_a = 1.0 - ease_in_out_cubic(seg_p(t, STEP_TIMES[4] - 0.4, STEP_TIMES[4]))
        draw_pipeline(draw, W // 2, HUD_CY, HUD_SCALE, active=step, alpha=hud_a, flash=flash)

    draw_anamorphic_drop(
        canvas, t_out,
        [
            (11.0, "cyan", 0.72), (16.0, "cyan", 0.92), (26.0, "cyan", 0.65), (32.0, "amber", 0.35),
            (38.0, "emerald", 0.35), (44.0, "cyan", 0.75), (49.0, "amber", 0.40), (54.0, "cyan", 0.40),
            (59.0, "violet", 0.40), (64.0, "emerald", 0.40), (69.0, "amber", 0.40), (74.0, "amber", 0.50),
            (92.0, "amber", 0.70), (97.18, "cyan", 0.40), (104.0, "emerald", 0.70), (113.5, "emerald", 0.40),
            (122.0, "violet", 0.60), (136.0, "amber", 0.96), (146.5, "cyan", 0.55), (154.0, "emerald", 0.75),
            (164.0, "cyan", 0.85),
        ],
    )

    draw = ImageDraw.Draw(canvas, "RGBA")
    draw_minimal_cinema_bar(draw, t_out)
    return canvas.convert("RGB")


def render_frame(frame_idx: int) -> bytes:
    rgb = render_frame_pil(frame_idx)
    return apply_cinema_post(rgb, frame_idx, bloom_strength=0.26)


def preload_assets() -> dict[str, Any]:
    assets: dict[str, Any] = {
        "hero_v3p05_keyed": load_keyed_floating_3d(ROOT / "out/cleanv2_3d_renders/hero_cv2_v3p_05.png", 1040, 820),
        "fb_spt100": load_cinema_3d_fullbleed(ROOT / "modern/paper/figures/hero_3d/spt100_3d_hero.png"),
        "fb_git": load_cinema_3d_fullbleed(ROOT / "modern/paper/figures/hero_3d/g1_git_optics_3d_hero.png"),
        "fb_nozzle": load_cinema_3d_fullbleed(ROOT / "modern/paper/figures/hero_3d/m1_magnetic_nozzle_3d_hero.png"),
        "fb_espray": load_cinema_3d_fullbleed(ROOT / "modern/paper/figures/hero_3d/e4_electrospray_p3m_3d_hero.png"),
        "fb_spokes": load_cinema_3d_fullbleed(ROOT / "modern/paper/figures/hero_3d/spokes_3d3v_hero.png"),
        "fb_brandt": load_cinema_3d_fullbleed(ROOT / "modern/paper/figures/hero_3d/brandt_hempt_3d_hero.png"),
        "powis_frames": load_powis_frames(target_size=720),
    }
    # Load both 150-frame live H100 movies (exact verified 1:1 physical panel boxes!)
    p163 = load_hd_movie_panels(
        ROOT / "out/cft_hempt_cleanv2_s3_movies_v3/renders/cv2_26d_s2_163_hd.mp4",
        y0=209, y1=567,
        panel_boxes_x=[(754, 1326), (101, 672)],
        panel_w=860, panel_h=580,
    )
    assets["dens_163"], assets["pot_163"] = p163[0], p163[1]

    p130 = load_hd_movie_panels(
        ROOT / "out/cft_hempt_cleanv2_s3_movies_v3/renders/cv2_26d_s2_130_hd.mp4",
        y0=168, y1=605,
        panel_boxes_x=[(754, 1326), (1408, 1979)],
        panel_w=860, panel_h=580,
    )
    assets["dens_130"], assets["vel_130"] = p130[0], p130[1]
    return assets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-only", action="store_true", help="Render QA keyframes into /tmp/hype_v5_qa and exit.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/4] Preloading real GPU 3D renders & dual live 150-frame H100 plasma movies ...")
    shared_assets = preload_assets()
    print(f"      Assets preloaded in {time.perf_counter() - t_start:.1f}s")

    if args.qa_only:
        init_worker(shared_assets)
        qa_dir = Path("/tmp/hype_v5_qa")
        qa_dir.mkdir(parents=True, exist_ok=True)
        qa_times = [3.0, 8.5, 13.5, 21.0, 29.0, 40.0, 46.5, 61.5, 78.0, 87.0, 95.0, 100.0, 109.0, 119.0, 124.5, 128.5, 133.0, 142.0, 151.0, 160.0, 171.0]
        for ts in qa_times:
            fidx = int(round(ts * FPS))
            raw = render_frame(fidx)
            im = Image.frombytes("RGB", (W, H), raw)
            im.save(qa_dir / f"qa_{ts:05.1f}s.png")
        print(f"Saved {len(qa_times)} QA keyframes to {qa_dir} in {time.perf_counter() - t_start:.1f}s")
        return

    t_aud = time.perf_counter()
    print(f"[2/4] Synthesizing {DURATION:.1f}s stereo 120 BPM cinema trailer score -> {OUT_AUDIO} ...")
    generate_soundtrack(OUT_AUDIO)
    print(f"      Score ready in {time.perf_counter() - t_aud:.1f}s")

    n_workers = max(2, min(10, (os.cpu_count() or 4) - 1))
    print(f"[3/4] Rendering {N_FRAMES} frames (1920x1080 @ {FPS}fps) across {n_workers} workers -> {OUT_VIDEO} ...")

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
        "-i", "pipe:0",
        "-i", str(OUT_AUDIO),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-maxrate", "7500k", "-bufsize", "15000k", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "256k", "-ar", str(SR),
        "-movflags", "+faststart", "-shortest",
        str(OUT_VIDEO),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    ctx = mp.get_context("fork")
    t2 = time.perf_counter()
    with ctx.Pool(processes=n_workers, initializer=init_worker, initargs=(shared_assets,)) as pool:
        for i, raw_frame in enumerate(pool.imap(render_frame, range(N_FRAMES), chunksize=10)):
            proc.stdin.write(raw_frame)
            if (i + 1) % 300 == 0 or (i + 1) == N_FRAMES:
                el = time.perf_counter() - t2
                fps_eff = (i + 1) / max(0.01, el)
                print(f"      Encoded {i + 1:4d}/{N_FRAMES} frames ({100.0 * (i + 1) / N_FRAMES:5.1f}%)  |  {fps_eff:5.1f} fps")

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with status {ret}")

    if OUT_AUDIO.exists():
        OUT_AUDIO.unlink()

    sz_mb = OUT_VIDEO.stat().st_size / (1024 * 1024)
    print(f"[4/4] Done! Saved {OUT_VIDEO} ({sz_mb:.2f} MB) in {time.perf_counter() - t_start:.1f}s total.")


if __name__ == "__main__":
    main()
