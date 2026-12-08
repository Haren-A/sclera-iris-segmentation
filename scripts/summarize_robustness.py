"""Write a status/evidence report without modifying baseline results or deployment."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "runs/robustness_20261208"
OUT = ROOT / "results/robustness_20261208"


def read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def main():
    protocol = read(EXPERIMENT / "protocol.json")
    settings = protocol["settings"]
    lines = ["# Close-up robustness follow-up — 8 December 2026", "",
             "The original close-up returned a low colour reading because the predicted sclera lay inside "
             "the iris and missed the red side regions. The fragmentation safeguard withholds that reading, "
             "but does not repair the mask or establish correctness on other uploads.", "",
             "## Completed baseline safeguard audit", "",
             "IoU below 0.5 is a descriptive error bin, not an inference threshold or a clinical label.", "",
             "| Dataset | Images | Readings accepted | Accepted with sclera IoU < 0.5 | Mean accepted sclera IoU |",
             "|---|---:|---:|---:|---:|"]
    audit = read(ROOT / "results/quality_gate_audit_20261208/summary.json", {})
    for name, result in audit.items():
        gate = result["current_guard"]
        lines.append(f"| {name.upper()} | {result['images']} | {gate['readings_available']} | "
                     f"{gate['accepted_with_sclera_iou_below_0_5']} | {gate['accepted_sclera_iou_mean']:.4f} |")
    lines += ["", "Passing these engineering safeguards does not certify a correct measurement region. "
              "MASD was previously inspected and is not a new independent holdout.", "",
              "## Frozen experiment", "", settings["training"], "", settings["crop_distribution"], "",
              settings["validation"], "", settings["selection"], "", settings["exclusions"], "",
              "| Training mode | Seed | Epochs saved | Selected epoch | Status |",
              "|---|---:|---:|---:|---|"]
    complete = True
    total_seconds = 0.0
    for seed in settings["seeds"]:
        for mode in settings["modes"]:
            run = EXPERIMENT / mode / f"seed{seed}"
            history = read(run / "history.json", [])
            done = read(run / "done.json")
            finished = bool(done and not done["smoke_only"] and done["epochs_completed"] == settings["epochs"])
            complete &= finished
            total_seconds += sum(row["seconds"] for row in history)
            lines.append(f"| {mode} | {seed} | {len(history)}/{settings['epochs']} | "
                         f"{done['best_epoch'] if done else 'pending'} | {'complete' if finished else 'incomplete'} |")
    lines += ["", f"Recorded epoch time: {total_seconds / 3600:.2f} hours (excludes startup and initial validation).", ""]
    for stage in ("validation", "holdout"):
        summary = read(OUT / stage / "summary.json", {})
        if summary:
            lines += [f"## {stage.title()} results", "",
                      "| Run | Native mIoU | Close mIoU | Medium mIoU | Selected epoch |",
                      "|---|---:|---:|---:|---:|"]
            for name, values in summary.items():
                lines.append(f"| {name} | {values['native']['miou_fg']:.4f} | "
                             f"{values['close']['miou_fg']:.4f} | {values['medium']['miou_fg']:.4f} | "
                             f"{values['checkpoint_epoch']} |")
            lines.append("")
    selection = read(OUT / "validation/selection.json")
    lines += ["## Decision and limits", ""]
    completion = read(OUT / "completion_status.json")
    if completion:
        lines += [f"Evaluation workflow status: `{completion['status']}`.", ""]
        if completion.get("error"):
            lines += [f"The workflow stopped with: {completion['error']}", ""]
    if not complete:
        lines.append("Training is incomplete. No replacement can be selected from this experiment yet.")
    elif selection is None:
        lines.append("Training is complete; full validation and candidate selection are pending.")
    elif not selection["eligible"]:
        lines.append("The mixed-crop candidate failed the frozen full-validation requirements. Retain the baseline.")
    else:
        lines.append(f"Seed {selection['selected_seed']} qualifies under the frozen validation requirements. "
                     "Qualification alone is not deployment or evidence of reliable arbitrary-upload measurement.")
        lines.append(f"Selected checkpoint: `{selection['checkpoint']}`; SHA-256: `{selection['checkpoint_sha256']}`.")
    if selection:
        lines += ["", "| Seed | Native mIoU change | Stress mIoU gain | Stress gain over control | Meets requirements |",
                  "|---|---:|---:|---:|---|"]
        for row in selection["checks"]:
            lines.append(f"| {row['seed']} | {row['native_miou_delta']:+.4f} | {row['stress_miou_gain']:+.4f} | "
                         f"{row['stress_gain_vs_matched_control']:+.4f} | {row['meets_requirements']} |")
    candidate_quality = read(OUT / "candidate_quality/summary.json", {})
    if candidate_quality:
        lines += ["", "## Fixed-candidate safeguard audit", "",
                  "| Dataset | Sclera IoU, all images | Readings accepted | Accepted with sclera IoU < 0.5 |",
                  "|---|---:|---:|---:|"]
        for name, result in candidate_quality.items():
            gate = result["current_guard"]
            lines.append(f"| {name.upper()} | {result['sclera_iou_all']:.4f} | {gate['readings_available']} | "
                         f"{gate['accepted_with_sclera_iou_below_0_5']} |")
    review = read(OUT / "closeup_review/summary.json")
    if review:
        lines += ["", "## Saved failure-image review", "", review["provenance"], "", review["limits"], "",
                  "| Model | Colour available | SRI | Sclera pixels used |",
                  "|---|---|---:|---:|"]
        for name, result in review["models"].items():
            red = result["redness"]
            lines.append(f"| {name} | {red['valid']} | {red['sri']} | {red['sclera_pixels_used']} |")
        visual = read(OUT / "closeup_review/visual_review.json")
        if visual:
            lines += ["", "### Completed visual review", "", visual["baseline_observation"], "",
                      visual["candidate_observation"], "", visual["measurement_interpretation"], "",
                      "Decision: " + visual["decision"]]
        else:
            lines += ["", "Inspect `closeup_review/*/overlay.jpg` and the saved masks before interpreting these readings."]
    launcher = read(OUT / "launcher_verification/verification.json")
    if launcher:
        lines += ["", "## Subsequent launcher update", "",
                  "At the user's request, `run_app.bat` now loads the selected close-up candidate with an "
                  "experimental notice. This supersedes the earlier baseline-retention decision for the batch "
                  "launcher. Direct Python startup retains the original baseline default. The known measurement "
                  "limitations remain. Actual batch startup, candidate identity, an upload and desktop/phone "
                  "browser checks passed; see `launcher_verification/verification.json`."]
    lines += ["", "The close/medium views use annotations to construct labelled framing stress tests. "
              "Deployment does not have annotations. These views do not substitute for new, subject-separated "
              "real-camera validation, calibrated rejection, or clinical redness labels.", "",
              "Baseline evidence: `results/quality_gate_audit_20261208/`. Training protocol and logs: "
              "`runs/robustness_20261208/`. Full per-image evaluation: `results/robustness_20261208/`. "
              "This report generator does not change checkpoints, historical tables or the app selector."]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
