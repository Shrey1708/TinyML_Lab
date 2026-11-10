import json

nb_path = r'd:\Trimester 5\TinyML\Lab 5 & 6\Lab6_Field_Trial_Voice_Emergency_Stop.ipynb'

with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

# ── Fix cell 15 (3b): Add upload fallback + skip already-recorded ──
nb['cells'][15]['source'] = [
    "# ── 3b. Record or Upload 10 clips (5 \"stop\" + 5 other words) ─────\n",
    "# Option A: Record via Colab mic (run this cell)\n",
    "# Option B: Upload pre-recorded WAVs (see Alternative 3b cell below)\n",
    "\n",
    "os.makedirs('worker_clips', exist_ok=True)\n",
    "\n",
    "WORKER_CLIPS = [\n",
    "    # (filename, spoken_word, true_label_index)\n",
    "    ('worker_clips/stop_1.wav',  'stop',  0),\n",
    "    ('worker_clips/stop_2.wav',  'stop',  0),\n",
    "    ('worker_clips/stop_3.wav',  'stop',  0),\n",
    "    ('worker_clips/stop_4.wav',  'stop',  0),\n",
    "    ('worker_clips/stop_5.wav',  'stop',  0),\n",
    "    ('worker_clips/top_1.wav',   'top',   1),   # tricky\n",
    "    ('worker_clips/shop_1.wav',  'shop',  1),   # tricky\n",
    "    ('worker_clips/go_1.wav',    'go',    1),\n",
    "    ('worker_clips/yes_1.wav',   'yes',   1),\n",
    "    ('worker_clips/hello_1.wav', 'hello', 1),\n",
    "]\n",
    "\n",
    "if IN_COLAB:\n",
    "    for fname, word, _ in WORKER_CLIPS:\n",
    "        if not os.path.exists(fname):\n",
    "            print(f\"\\n--- Say \\\"{word}\\\" ---\")\n",
    "            record_audio_colab(fname, seconds=1.5)\n",
    "        else:\n",
    "            print(f\"  ⏭️  {fname} already exists, skipping.\")\n",
    "else:\n",
    "    print(\"⚠️ Not in Colab — please upload clips using the Alternative 3b cell below.\")\n",
    "\n",
    "# Show what we have\n",
    "existing = [f for f, _, _ in WORKER_CLIPS if os.path.exists(f)]\n",
    "missing  = [f for f, _, _ in WORKER_CLIPS if not os.path.exists(f)]\n",
    "print(f\"\\n✅ {len(existing)}/{len(WORKER_CLIPS)} clips ready.\")\n",
    "if missing:\n",
    "    print(f\"❌ Missing {len(missing)} clips: {missing}\")\n",
    "    print(\"   → Run the Alternative 3b cell to upload them.\")\n",
]

# ── Fix cell 16 (Alternative 3b): Make it active, not commented out ──
nb['cells'][16]['source'] = [
    "# ── ALTERNATIVE 3b: Upload pre-recorded WAV files ─────────────────\n",
    "# Use this if recording via mic didn't work or you're not in Colab.\n",
    "# Record 10 clips on your phone/computer, then upload them here.\n",
    "#\n",
    "# Expected filenames:\n",
    "#   stop_1.wav, stop_2.wav, stop_3.wav, stop_4.wav, stop_5.wav\n",
    "#   top_1.wav, shop_1.wav, go_1.wav, yes_1.wav, hello_1.wav\n",
    "\n",
    "os.makedirs('worker_clips', exist_ok=True)\n",
    "\n",
    "try:\n",
    "    from google.colab import files as colab_files\n",
    "    print(\"📂 Select your 10 WAV files to upload...\")\n",
    "    uploaded = colab_files.upload()\n",
    "    for name, data in uploaded.items():\n",
    "        dest = f'worker_clips/{name}'\n",
    "        with open(dest, 'wb') as f:\n",
    "            f.write(data)\n",
    "        print(f\"  ✅ Saved → {dest}\")\n",
    "except ImportError:\n",
    "    print(\"Not in Colab. Place your WAV files in the worker_clips/ folder manually.\")\n",
    "\n",
    "print(f\"\\nFiles in worker_clips/: {os.listdir('worker_clips')}\")\n",
]

# ── Fix cell 17 (3c): Check files exist before inference ──────────
nb['cells'][17]['source'] = [
    "# ── 3c. Test each worker clip ─────────────────────────────────────\n",
    "# Check that all clips exist first\n",
    "missing = [f for f, _, _ in WORKER_CLIPS if not os.path.exists(f)]\n",
    "if missing:\n",
    "    print(f\"❌ {len(missing)} clips not found: {missing}\")\n",
    "    print(\"   Please run cell 3b (record) or Alternative 3b (upload) first!\")\n",
    "else:\n",
    "    print(\"=\" * 75)\n",
    "    print(f\"{'#':<4} {'Word Spoken':<14} {'Predicted':<12} \"\n",
    "          f\"{'stop':>8} {'unknown':>8} {'silence':>8}  Result\")\n",
    "    print(\"=\" * 75)\n",
    "\n",
    "    worker_correct = 0\n",
    "\n",
    "    for i, (fname, word, true_label) in enumerate(WORKER_CLIPS):\n",
    "        wav = load_wav(fname)\n",
    "        pred, probs = run_inference(wav)\n",
    "\n",
    "        if true_label == 0:  # stop\n",
    "            action = '🛑 BELT STOPPED' if pred == 0 else '⚠️ MISSED'\n",
    "        else:                # not stop\n",
    "            action = '✅ Ignored' if pred != 0 else '🔔 FALSE ALARM'\n",
    "\n",
    "        is_correct = (pred == true_label)\n",
    "        worker_correct += int(is_correct)\n",
    "\n",
    "        print(f\"{i+1:<4} {word:<14} {CLASS_NAMES[pred]:<12} \"\n",
    "              f\"{probs[0]:>8.3f} {probs[1]:>8.3f} {probs[2]:>8.3f}  {action}\")\n",
    "\n",
    "    print(\"=\" * 75)\n",
    "    print(f\"Worker clip accuracy: {worker_correct}/{len(WORKER_CLIPS)} \"\n",
    "          f\"({worker_correct/len(WORKER_CLIPS)*100:.0f}%)\")\n",
    "    print(\"\\nNote: 'top' and 'shop' may cause false alarms — this is expected\\n\"\n",
    "          \"because they sound similar to 'stop'.\")\n",
]

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print("Done — cells 15, 16, 17 updated.")

