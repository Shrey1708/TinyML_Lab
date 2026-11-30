import argparse
import json
import os
import sys
import threading
import time

import numpy as np
import sounddevice as sd

# ---- Audio features: MUST be identical to kws_esp32.ipynb (cell 3) ----
SR = 16000          # samples per second
CLIP = 16000        # 1 second of audio
FRAME = 480         # 30 ms window
STEP = 320          # 20 ms hop
NFFT = 512
N_MEL = 40
N_FRAMES = 49       # (16000 - 480) // 320 + 1

SYNC_HEADER = b"\xaa\x55KW"


def _mel_filterbank(n_mel=N_MEL, n_fft=NFFT, sr=SR, fmin=20.0, fmax=7600.0):
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mel + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_fft // 2 + 1, n_mel), dtype=np.float32)
    for m in range(1, n_mel + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[k, m - 1] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[k, m - 1] = (r - k) / max(r - c, 1)
    return fb


MEL_FB = _mel_filterbank()
WINDOW = np.hanning(FRAME).astype(np.float32)
FRAME_IDX = np.arange(FRAME)[None, :] + STEP * np.arange(N_FRAMES)[:, None]


def features(audio):
    """audio: float32 in [-1, 1] -> log-mel spectrogram (49, 40)"""
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < CLIP:
        audio = np.pad(audio, (0, CLIP - len(audio)))
    audio = np.clip(audio[:CLIP], -1.0, 1.0)
    frames = audio[FRAME_IDX] * WINDOW
    power = np.abs(np.fft.rfft(frames, NFFT)) ** 2
    logmel = np.log(power @ MEL_FB + 1e-6)
    return (logmel - logmel.mean()).astype(np.float32)


def quantize(feat, in_scale, in_zp):
    """Quantize float32 spectrogram to int8 using kws_meta.json parameters."""
    return np.clip(np.round(feat / in_scale) + in_zp, -128, 127).astype(np.int8)


def load_meta(meta_path):
    if not os.path.exists(meta_path):
        script_dir_meta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kws_meta.json")
        if os.path.exists(script_dir_meta):
            meta_path = script_dir_meta
        else:
            raise FileNotFoundError(
                f"Could not find kws_meta.json at '{meta_path}'. "
                "Copy kws_meta.json into the laptop folder or pass --meta."
            )
    with open(meta_path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    if int(meta["n_frames"]) != N_FRAMES or int(meta["n_mel"]) != N_MEL:
        raise ValueError(
            f"Metadata shape ({meta['n_frames']}, {meta['n_mel']}) "
            f"does not match ({N_FRAMES}, {N_MEL})."
        )
    return meta


def wait_for_esp32_ready(ser, wait_seconds=2.5):
    """Read boot lines after serial open so READY arena_used=... is displayed if board resets."""
    deadline = time.monotonic() + wait_seconds
    prev_timeout = ser.timeout
    ser.timeout = 0.25
    try:
        while time.monotonic() < deadline:
            raw = ser.readline()
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                print(f"[ESP32] {line}", flush=True)
                if line.startswith("READY"):
                    break
    finally:
        ser.timeout = prev_timeout


def parse_args():
    default_meta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kws_meta.json")
    parser = argparse.ArgumentParser(
        description="Stream 1-second log-mel spectrograms from laptop mic to ESP32."
    )
    parser.add_argument("--port", help="Serial port (e.g. COM5, /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200, help="Serial baud rate (default: 115200)")
    parser.add_argument("--meta", default=default_meta, help="Path to kws_meta.json")
    parser.add_argument(
        "--interval", type=float, default=0.5, help="Inference interval in seconds (default: 0.5)"
    )
    parser.add_argument("--device", type=int, default=None, help="Optional input audio device index")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return 0

    if not args.port:
        print("Error: --port is required (for example: python laptop_kws.py --port COM5)", file=sys.stderr)
        return 2

    try:
        import serial
    except ImportError:
        print(
            "Error: pyserial is not installed. Run:\n  pip install numpy sounddevice pyserial",
            file=sys.stderr,
        )
        return 1

    meta = load_meta(args.meta)
    in_scale = float(meta["input_scale"])
    in_zp = int(meta["input_zero_point"])

    ring = np.zeros(CLIP, dtype=np.float32)
    ring_lock = threading.Lock()

    def audio_callback(indata, frames, time_info, status):
        if status:
            print(f"[audio] {status}", file=sys.stderr, flush=True)
        samples = indata[:, 0].astype(np.float32, copy=False)
        n = len(samples)
        with ring_lock:
            if n >= CLIP:
                ring[:] = samples[-CLIP:]
            else:
                ring[:-n] = ring[n:]
                ring[-n:] = samples

    ser = serial.Serial(args.port, args.baud, timeout=1.5)
    try:
        wait_for_esp32_ready(ser)
        ser.reset_input_buffer()

        with sd.InputStream(
            samplerate=SR,
            channels=1,
            dtype="float32",
            blocksize=STEP,
            device=args.device,
            callback=audio_callback,
        ):
            print("Listening... (say 'on' or 'off'; Ctrl+C to stop)", flush=True)
            next_tick = time.monotonic() + args.interval
            while True:
                now = time.monotonic()
                if now < next_tick:
                    time.sleep(next_tick - now)
                next_tick += args.interval
                if time.monotonic() - next_tick > args.interval:
                    next_tick = time.monotonic() + args.interval

                with ring_lock:
                    audio_snapshot = ring.copy()

                spec = features(audio_snapshot)
                q_payload = quantize(spec, in_scale, in_zp).tobytes()
                ser.write(SYNC_HEADER + q_payload)
                ser.flush()

                reply = ser.readline().decode("utf-8", errors="replace").strip()
                if reply:
                    print(f"[{time.strftime('%H:%M:%S')}] {reply}", flush=True)
                else:
                    print(f"[{time.strftime('%H:%M:%S')}] (no response from ESP32)", flush=True)
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        ser.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
