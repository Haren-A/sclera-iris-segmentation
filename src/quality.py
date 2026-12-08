"""Conservative demo safeguards, not a calibrated eye detector or medical assessment."""
import cv2
import numpy as np

MIN_COLOUR_PIXELS = 100  # model-resolution support floor; engineering guard, not clinical threshold


def assess_quality(rgb, pred, prob, valid, glare):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    pixels = gray[valid]
    blur = float(cv2.Laplacian(gray, cv2.CV_32F)[valid].var())
    dark = float((pixels < 10).mean())
    bright = float((pixels > 245).mean())
    sclera = (pred == 1) & valid
    eye = (pred > 0) & valid
    fraction = float(eye.sum() / max(1, valid.sum()))
    confidence = float(prob.max(0)[eye].mean()) if eye.any() else None
    glare_fraction = float((glare & sclera).sum() / max(1, sclera.sum()))
    warnings, reasons = [], []
    if blur < 8:
        warnings.append("Very little image detail was found; blur may affect segmentation.")
    if dark > 0.8 or bright > 0.8:
        reasons.append("Most of the image is underexposed or overexposed.")
    if fraction < 0.002:
        reasons.append("Too little eye area was found for reliable colour analysis.")
    if fraction > 0.35:
        warnings.append("The eye occupies much more of the image than the training examples; framing may affect accuracy.")
    if confidence is not None and confidence < 0.6:
        reasons.append("The predicted eye regions have low model confidence.")
    if glare_fraction > 0.5:
        reasons.append("Reflection covers most of the predicted sclera.")
    if int((sclera & ~glare).sum()) < MIN_COLOUR_PIXELS:
        reasons.append(f"Fewer than {MIN_COLOUR_PIXELS} usable sclera pixels were found at model resolution.")
    # Inspect the unprocessed prediction: cleanup must not hide fragmented anatomy.
    raw_iris = (prob.argmax(0) == 2) & valid
    iris_areas = cv2.connectedComponentsWithStats(raw_iris.astype(np.uint8))[2][1:, cv2.CC_STAT_AREA]
    large_iris_regions = int((iris_areas > 0.25 * iris_areas.max()).sum()) if len(iris_areas) else 0
    if large_iris_regions >= 2:
        reasons.append("Multiple substantial iris regions were predicted. Segmentation may be fragmented "
                       "or contain more than one eye; inspect the overlay. Colour measurement is withheld.")
    return {"blur_laplacian_variance": blur, "dark_fraction": dark, "bright_fraction": bright,
            "eye_fraction": fraction, "eye_confidence": confidence, "sclera_glare_fraction": glare_fraction,
            "large_iris_regions": large_iris_regions,
            "colour_valid": not reasons, "colour_invalid_reasons": reasons, "warnings": warnings + reasons,
            "threshold_basis": "Conservative engineering safeguards; not calibrated probabilities or an eye detector."}
