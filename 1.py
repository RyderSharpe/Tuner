import tkinter as tk
from tkinter import Canvas
import numpy as np
import sounddevice as sd
import math
from collections import deque

# ============== CONFIG (piano-friendly) ==============
SR = 48000                 # 48 kHz behaves well on Windows/webcams
BLOCK = 8192               # long window improves low notes (A0 ~27.5 Hz)
HOP   = BLOCK // 4
CHANNELS = 1

# Pitch search range: full piano
FMIN, FMAX = 27.0, 4200.0

# Start with A4=440 but we’ll let you calibrate in-app
A4 = 440.0

# Silence gate / hysteresis (in dBFS)
SILENCE_DB = -55.0         # treat below this as silence (raise to -50 if too jumpy)
UNHOLD_DB  = -52.0         # level to “wake up” after being silent

# Spectrum smoothing (0..1), higher = smoother/slower
SPEC_SMOOTH_ALPHA = 0.65

# UI sizes/colors
WAVE_W, WAVE_H = 900, 220
SPEC_W, SPEC_H = 900, 160
ENV_W,  ENV_H  = 440, 120
PHOSPHOR      = "#00ff80"
PHOSPHOR_DIM  = "#1a8f5e"
BG            = "black"

# ============== Helpers ==============
def dbfs(x):
    x = max(float(x), 1e-12)
    return 20.0 * math.log10(x)

def rms_db(buf):
    return dbfs(np.sqrt(np.mean(buf.astype(np.float64)**2)))

def midi_to_freq(m, a4=A4):
    # A4 = MIDI 69
    return a4 * (2.0 ** ((m - 69) / 12.0))

def freq_to_midi(f, a4=A4):
    return 69 + 12 * math.log2(f / a4)

NOTE_NAMES = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"]
def midi_to_name(m):
    m = int(round(m))
    name = NOTE_NAMES[m % 12]
    octave = (m // 12) - 1
    return f"{name}{octave}"

# ============== State ==============
ring = deque(maxlen=BLOCK*8)
for _ in range(BLOCK*8): ring.append(0.0)

peak_db = -120.0
rms_db_last = -120.0

bars = 64
spec_smooth = np.zeros(bars, dtype=np.float64)

# Pitch smoothing / hold
last_good_freq = 0.0
pitch_hist = deque(maxlen=9)
held_note_text = "NOTE: ---"

# Calibration state
cal_A4 = A4

# ============== Harmonic Summation Pitch (grid over musical notes) ==============
# Precompute a grid of candidate fundamentals at musical semitone steps
# We’ll score each candidate by summing energy at its harmonics.
midi_min = int(round(freq_to_midi(FMIN, A4)))
midi_max = int(round(freq_to_midi(FMAX, A4)))
midi_grid = np.arange(midi_min, midi_max + 1)
# small sub-semitone refinement around the best (±25 cents ~ ±0.25 semitones)
refine_cents = np.array([-0.25, 0.0, 0.25])  # coarse refinement

def harmonic_summation_pitch(buf, sr, a4):
    """Return fundamental frequency via harmonic summation over a musical grid."""
    # gate silence early
    if rms_db(buf) < SILENCE_DB:
        return 0.0

    x = buf - np.mean(buf)
    win = np.hanning(len(x))
    # zero-pad to improve frequency resolution of harmonic peaks
    nfft = 1
    while nfft < len(x) * 2:
        nfft *= 2
    spec = np.fft.rfft(x * win, n=nfft)
    mag = np.abs(spec)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)

    # quick helper to get average magnitude around a target frequency
    def band_power(f0):
        if f0 <= 0 or f0 > freqs[-1]:
            return 0.0
        # one-bin radius (~frequency resolution)
        bin_w = freqs[1] - freqs[0]
        bw = max(bin_w * 1.5, 5.0)  # minimum ~5 Hz to be tolerant
        idx = (freqs >= (f0 - bw)) & (freqs <= (f0 + bw))
        if not np.any(idx):
            return 0.0
        return float(np.mean(mag[idx]))

    # Score each candidate by summing its first few harmonics with 1/h weighting
    # More harmonics helps piano (weak fundamental).
    max_harm = 8
    best_score = 0.0
    best_freq = 0.0

    for m in midi_grid:
        base_f = midi_to_freq(m, a4)
        if base_f < FMIN or base_f > FMAX:
            continue

        # small local refinement around ±25 cents
        for cents in refine_cents:
            f0 = base_f * (2.0 ** (cents / 1200.0))
            score = 0.0
            for h in range(1, max_harm+1):
                score += band_power(h * f0) / h
            if score > best_score:
                best_score = score
                best_freq  = f0

    return best_freq if best_score > 0 else 0.0

# ============== Audio callback ==============
def audio_callback(indata, frames, time_info, status):
    global peak_db, rms_db_last
    mono = indata[:, 0] if indata.ndim > 1 else indata
    ring.extend(mono.tolist())
    peak_db = dbfs(np.max(np.abs(mono)))
    rms_db_last = rms_db(mono)

# ============== UI ==============
root = tk.Tk()
root.title("RETRO PIANO TUNER (stable, no cents)")
root.configure(bg=BG)
retro_font = ("Courier New", 12, "bold")

hdr = tk.Frame(root, bg=BG); hdr.pack(fill="x", padx=10, pady=6)
title_lbl = tk.Label(hdr, text=f"RETRO ANALYZER  //  PIANO TUNER  (A4 = {int(A4)} Hz)",
                     fg=PHOSPHOR, bg=BG, font=("Courier New", 14, "bold"))
title_lbl.pack(side="left")

wave_canvas = Canvas(root, width=WAVE_W, height=WAVE_H, bg=BG,
                     highlightthickness=1, highlightbackground=PHOSPHOR_DIM)
wave_canvas.pack(padx=10, pady=6, fill="x")

row2 = tk.Frame(root, bg=BG); row2.pack(fill="x", padx=10)
spec_canvas = Canvas(row2, width=SPEC_W, height=SPEC_H, bg=BG,
                     highlightthickness=1, highlightbackground=PHOSPHOR_DIM)
spec_canvas.pack(side="left", pady=6)
right_col = tk.Frame(row2, bg=BG); right_col.pack(side="left", padx=10)
env_canvas = Canvas(right_col, width=ENV_W, height=ENV_H, bg=BG,
                    highlightthickness=1, highlightbackground=PHOSPHOR_DIM)
env_canvas.pack(pady=(6,10))

params = tk.Frame(root, bg=BG); params.pack(fill="x", padx=10, pady=(0,8))
lbl_sr   = tk.Label(params, text=f"SAMPLE RATE: {SR} Hz", fg=PHOSPHOR, bg=BG, font=retro_font)
lbl_blk  = tk.Label(params, text=f"BLOCK: {BLOCK}", fg=PHOSPHOR, bg=BG, font=retro_font)
lbl_peak = tk.Label(params, text=f"PEAK: --- dBFS", fg=PHOSPHOR, bg=BG, font=retro_font)
lbl_rms  = tk.Label(params, text=f"RMS:  --- dBFS", fg=PHOSPHOR, bg=BG, font=retro_font)
lbl_note = tk.Label(params, text="NOTE: ---", fg=PHOSPHOR, bg=BG, font=retro_font)
for w in (lbl_sr, lbl_blk, lbl_peak, lbl_rms, lbl_note):
    w.pack(side="left", padx=(0,18))

# Controls
ctrls = tk.Frame(root, bg=BG); ctrls.pack(fill="x", padx=10, pady=(0,10))
running = True
def toggle_run():
    global running
    running = not running
    btn_run.config(text="STOP" if running else "RUN")
btn_run = tk.Button(ctrls, text="STOP", command=toggle_run, fg=PHOSPHOR, bg="#00150c")
btn_run.pack(side="left", padx=(0,10))

def calibrate_a4():
    # Play A4 on piano, then click. We take the current detected freq (if valid) as new A4.
    global cal_A4, A4, midi_min, midi_max, midi_grid
    buf = np.array(ring)[-BLOCK:]
    f = harmonic_summation_pitch(buf, SR, cal_A4)
    if f > 300 and f < 600:   # plausible A4 neighbourhood
        A4 = f
        cal_A4 = f
        title_lbl.config(text=f"RETRO ANALYZER  //  PIANO TUNER  (A4 = {A4:.1f} Hz)")
        # Rebuild MIDI grid with new A4 mapping (keeps note labels aligned)
        midi_min = int(round(freq_to_midi(FMIN, A4)))
        midi_max = int(round(freq_to_midi(FMAX, A4)))
        midi_grid[:] = np.arange(midi_min, midi_max + 1)
        # feedback
        lbl_note.config(text=f"NOTE: A4  {A4:.1f} Hz (calibrated)")
    else:
        lbl_note.config(text="NOTE: ---  (Calibrate when A4 is sounding)")
btn_cal = tk.Button(ctrls, text="Calibrate A4", command=calibrate_a4, fg=PHOSPHOR, bg="#00150c")
btn_cal.pack(side="left")

# ============== Drawing ==============
def draw_grid(cnv, w, h, xstep, ystep):
    for x in range(0, w, xstep):
        cnv.create_line(x, 0, x, h, fill=PHOSPHOR_DIM)
    for y in range(0, h, ystep):
        cnv.create_line(0, y, w, y, fill=PHOSPHOR_DIM)

_env_vals = deque([0.0]*ENV_W, maxlen=ENV_W)

def draw_waveform():
    wave_canvas.delete("all")
    draw_grid(wave_canvas, WAVE_W, WAVE_H, 60, 40)
    buf = np.array(ring)[-WAVE_W:]
    if buf.size < 2: return
    buf = buf - np.mean(buf)
    y0 = WAVE_H // 2
    scale = (WAVE_H * 0.48)
    pts = []
    for x in range(buf.size):
        y = int(y0 - buf[x] * scale)
        pts.extend([x, y])
    wave_canvas.create_line(pts, fill=PHOSPHOR, width=1)

def draw_spectrum():
    global spec_smooth
    spec_canvas.delete("all")
    draw_grid(spec_canvas, SPEC_W, SPEC_H, 60, 32)

    buf = np.array(ring)[-BLOCK:]
    if buf.size < BLOCK:
        return
    if rms_db(buf) < SILENCE_DB:
        spec_smooth *= 0.9  # decay in silence
    else:
        x = buf - np.mean(buf)
        win = np.hanning(BLOCK)
        fft = np.fft.rfft(x * win)
        mag = np.abs(fft)
        freqs = np.fft.rfftfreq(BLOCK, 1.0 / SR)
        min_f, max_f = 30, SR/2
        edges = np.logspace(np.log10(min_f), np.log10(max_f), bars+1)
        new_bars = np.zeros(bars, dtype=np.float64)
        for i in range(bars):
            idx = (freqs >= edges[i]) & (freqs < edges[i+1])
            if np.any(idx):
                new_bars[i] = np.mean(mag[idx])
        spec_smooth = SPEC_SMOOTH_ALPHA*spec_smooth + (1.0-SPEC_SMOOTH_ALPHA)*new_bars

    m = np.max(spec_smooth) + 1e-12
    step = SPEC_W / bars
    for i in range(bars):
        h = int((spec_smooth[i]/m) * (SPEC_H * 0.92))
        x0 = int(i*step)+1
        spec_canvas.create_rectangle(x0, SPEC_H-h, int(x0+step)-2, SPEC_H,
                                     outline="", fill=PHOSPHOR)

def draw_envelope():
    env_canvas.delete("all")
    draw_grid(env_canvas, ENV_W, ENV_H, 44, 30)
    buf = np.array(ring)[-BLOCK:]
    if buf.size > 0:
        env = float(np.mean(np.abs(buf)))
        prev = _env_vals[-1]
        alpha = 0.12 if env > prev else 0.28
        val = prev + (env - prev) * alpha
        _env_vals.append(val)
    mid = ENV_H // 2
    scale = ENV_H * 0.9
    pts_top, pts_bot = [], []
    for x, v in enumerate(_env_vals):
        y = int(mid - v * scale * 0.5)
        y2 = int(mid + v * scale * 0.5)
        pts_top.extend([x, y]); pts_bot.extend([x, y2])
    if len(pts_top) > 2:
        env_canvas.create_line(pts_top, fill=PHOSPHOR)
        env_canvas.create_line(pts_bot, fill=PHOSPHOR)

# ============== Note update (with hold + smoothing) ==============
was_silent = True

def update_note():
    global last_good_freq, held_note_text, was_silent
    buf = np.array(ring)[-BLOCK:]
    if buf.size < BLOCK:
        lbl_note.config(text=held_note_text)
        return

    level = rms_db(buf)
    if was_silent:
        if level < UNHOLD_DB:
            lbl_note.config(text=held_note_text)
            return
        else:
            was_silent = False

    if level < SILENCE_DB:
        # enter silent hold
        was_silent = True
        pitch_hist.clear()
        lbl_note.config(text=held_note_text)
        return

    f = harmonic_summation_pitch(buf, SR, cal_A4)
    if f > 0:
        pitch_hist.append(f)
        f_med = float(np.median(pitch_hist))
        m = freq_to_midi(f_med, cal_A4)
        name = midi_to_name(m)
        held_note_text = f"NOTE: {name}  {f_med:6.1f} Hz"
        lbl_note.config(text=held_note_text)
        last_good_freq = f_med
    else:
        lbl_note.config(text=held_note_text)

# ============== Main loop ==============
def tick():
    if running:
        draw_waveform()
        draw_spectrum()
        draw_envelope()
        # meters
        lbl_peak.config(text=f"PEAK: {peak_db:5.1f} dBFS")
        lbl_rms.config(text=f"RMS:  {rms_db_last:5.1f} dBFS")
        update_note()
    root.after(33, tick)

# ============== Audio start (prefer Logitech mic) ==============
def find_best_input_device():
    try:
        devices = sd.query_devices()
    except Exception:
        return None
    for i, d in enumerate(devices):
        if d.get('max_input_channels', 0) > 0 and "logi" in (d.get('name') or '').lower():
            return i
    try:
        return sd.default.device[0]
    except Exception:
        return None

try:
    dev_index = find_best_input_device()
    stream = sd.InputStream(
        device=dev_index,
        callback=audio_callback,
        channels=CHANNELS,
        samplerate=SR,
        blocksize=HOP,
        dtype="float32"
    )
    stream.start()
    print(f"Mic stream started (device {dev_index})")
except Exception as e:
    print("Mic not available, simulating signal instead:", e)
    def fake_callback():
        t = np.arange(HOP) / SR
        s = (np.sin(2*np.pi*220*t) + 0.5*np.sin(2*np.pi*440*t+0.3))
        ring.extend(s.tolist())
        root.after(10, fake_callback)
    root.after(10, fake_callback)

tick()
root.mainloop()
