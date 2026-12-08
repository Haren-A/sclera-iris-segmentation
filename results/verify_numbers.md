# Independent verification of reported numbers (scripts/verify_numbers.py)

- [x] per-image CSVs cover exactly the 1,560 test images: 20 files, problems: []
- [x] ablation.csv equals the mean of the per-image files: max abs difference 0.0e+00
- [x] ablation.md and REPORT.md tables match ablation.csv: row mismatches 0, table copied into REPORT: True
- [x] all 10 runs trained 15 epochs; checkpoint = best validation epoch: max diff log vs done.json 4.8e-06
- [x] IoU recomputed from raw JPG/PNG files with independent code matches the CSV: 60 images, mean |diff| 0.0005, max 0.0028 (small differences come only from JPEG decode + bf16 non-determinism)
- [x] an all-background prediction scores ~0 sclera IoU (metric not inflated by background): 0.0000
- [x] test mIoU is not above validation (no sign of leakage): test - val per row: [-0.0075, -0.0064, -0.0073, -0.0078, -0.007]
- [x] redness index recomputed independently matches redness_test.csv: 30 images, max diff 5.6e-17
- [x] MASD table equals masd_per_image.csv: mean sclera IoU 0.1458, n=2584
- [x] matching table equals matching.json: ground-truth mask|all pairs: EER 36.3%, ground-truth mask|cross-session genuine only: EER 37.5%, predicted mask|all pairs: EER 33.2%, predicted mask|cross-session genuine only: EER 34.0%
- [x] all figures referenced in REPORT.md exist: 7 referenced, missing []

Overall: ALL CHECKS PASSED
