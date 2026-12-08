# Live demonstration checklist

## Before presenting

- Connect AC power and use the laptop's normal high-performance cooling setting.
- Keep the selected checkpoint, eight sample images and result files locally available. OneDrive placeholders must be downloaded beforehand.
- Run `python -B -m pytest -q tests` and confirm the result; inspect `FINAL_VERIFICATION.md` for the last complete audit.
- Start `run_app.bat` or `python app/server.py`. The app binds to localhost. Use `--no-browser` if opening the browser manually.
- Open `http://127.0.0.1:8000`. Confirm the GPU/CPU chip. Close unrelated GPU-heavy applications.
- Test one successful sample, one hard sample, model comparison, and mask/JSON downloads. Keep `results/audit_20261207/ui/` as a screenshot fallback.
- For an offline demo, turn off networking once the page is loaded, reload it, and run a sample. App inference constructs models without downloading pretrained weights.
- Do not distribute the datasets, personal eye photos or their backups without applicable permission. A local demo is not permission to publish the data.

## Five-minute sequence

1. **0:00-0:30:** Explain pixel-level segmentation into background, sclera and iris; the pupil is background in these annotations.
2. **0:30-1:30:** Select a sample. Show original, overlay, class toggles, opacity and before/after slider. Read IoU and Dice only because this sample has a bound annotation.
3. **1:30-2:15:** Show ground truth and magenta errors. Explain that masks may contain annotation mistakes. Compare U-Net with the selected ResNet34 model on the same sample.
4. **2:15-3:00:** Show measured sclera, excluded glare, SRI and LAB values, then iris crop and download. Explain the minimum-support safeguard and lack of clinical labels.
5. **3:00-4:00:** Show the five-model ablation and difficult cases. Explain negligible attention/preprocessing effects and why high pixel accuracy is misleading.
6. **4:00-5:00:** Show MASD failure and the separate framing experiment. Explain the UBIPr tradeoff and the weak cross-session matching result. End with supported scope and future validation needs.

## Failure cases to demonstrate honestly

- Upload a text file: show the actionable format error.
- Try a grayscale or portrait image: show crop/colour guidance.
- Use a hard sample: show errors, sparse regions or measurement suppression as applicable; do not promise every failure will be detected automatically.
- A random non-eye image may produce confident masks. The app has no validated eye detector and softmax scores are not calibrated correctness probabilities.
- The preprocessing tab is a preview for raw-input models. It is not the input used by the selected raw checkpoint.

## Recovery

- Server unavailable: relaunch `run_app.bat`, then reload the page.
- Missing checkpoint: restore the locally supplied `runs/resunet34_raw/seed0/best.pt`; do not retrain during the presentation.
- No GPU: CPU fallback is tested but slower. Training/evaluation scripts still intentionally require CUDA.
- Missing comparison model: continue with the selected model; the endpoint reports the missing file.
- Browser mismatch: Chromium was exercised by the audit. Other browsers need a rehearsal; do not claim untested compatibility.

Avoid last-minute library upgrades, threshold tuning on test examples, changing splits, replacing checkpoints or hiding external-domain failures.
