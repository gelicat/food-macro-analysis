# fixed the def class lab: the ranges of LAB 
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

def normalize_lighting(img):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)
    # FIX 1: Use CLAHE instead of equalizeHist to avoid aggressive darkening.
    # CLAHE limits contrast amplification per tile, preserving natural brightness
    # while still improving local contrast for better classification.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L = clahe.apply(L)
    merged = cv2.merge((L, A, B))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)

def build_non_food_mask(img_bgr):
    """
    Returns a binary mask (1 = non-food) for pixels that match common
    vessel/plate colors: blue-gray ceramics, white/gray plates, and
    plain gray surfaces. Uses HSV ranges so it's lighting-tolerant.
    """
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # Blue-gray bowls / ceramic (hue 90-140, low-mid saturation)
    blue_gray = cv2.inRange(hsv,
                            np.array([90,  15,  40]),
                            np.array([140, 120, 200]))

    # Neutral gray plates / surfaces (any hue, very low saturation)
    gray_plate = cv2.inRange(hsv,
                             np.array([0,   0,  30]),
                             np.array([180, 30, 180]))

    combined = cv2.bitwise_or(blue_gray, gray_plate)

    # Morphological clean-up: remove speckles, keep large solid regions
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)

    return (combined > 0).astype(np.uint8)


def remove_background_advanced(img):
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.15), int(h * 0.15), int(w * 0.7), int(h * 0.7))
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img, mask, rect, bg_model, fg_model, 5, cv2.GC_INIT_WITH_RECT)
    mask_gc = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_contour = np.zeros((h, w), np.uint8)
    if contours:
        largest = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
        cv2.drawContours(mask_contour, largest, -1, 1, -1)

    combined = cv2.bitwise_or(mask_gc, cv2.erode(mask_contour, None))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)

    # Subtract vessel/plate pixels from the food mask
    non_food = build_non_food_mask(img)
    combined = cv2.bitwise_and(combined, cv2.bitwise_not(non_food))

    # Re-clean after subtraction to remove any thin leftover edges
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)

    result = img * combined[:, :, None]
    return result, combined.astype(bool)

def calculate_texture(gray, laplacian, mask):
    if not np.any(mask):
        return {"variance": 0, "complexity": 0}
    pixels = gray[mask]
    lap = laplacian[mask]
    variance = np.var(pixels)
    complexity = np.var(lap) / (np.mean(np.abs(lap)) + 1e-5)
    return {"variance": variance, "complexity": complexity}

def extract_dominant_colors(img, mask, k=5):
    pixels = img[mask]
    if len(pixels) < k:
        return [], None
    pixels = np.float32(pixels)
    _, labels, centers = cv2.kmeans(
        pixels, k, None,
        (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2),
        10, cv2.KMEANS_RANDOM_CENTERS
    )
    counts = np.bincount(labels.flatten())
    total = np.sum(counts)
    clusters = []
    for i in range(k):
        clusters.append({"color": centers[i], "percentage": counts[i] / total})
    # Return labels_flat alongside clusters so callers can build
    # a per-pixel cluster map without re-running k-means
    return clusters, labels.flatten()

def classify_color_lab(color):
    lab = cv2.cvtColor(np.uint8([[color]]), cv2.COLOR_RGB2LAB)[0][0]
    L, A, B = int(lab[0]), int(lab[1]), int(lab[2])  # cast to int — avoids uint8 overflow in abs()

    # Pure white: very bright, neutral chroma
    if L > 170 and abs(A - 128) < 18 and abs(B - 128) < 18:
        return "white"

    # Green: low A (green axis) — catches both bright and dark/olive greens.
    # Must come BEFORE yellow so that olive/cooked greens (high B but low A)
    # are not mistakenly labeled yellow.
    if A < 124:
        return "green"

    # True yellow: bright AND strongly warm — raise B threshold so light
    # beige/tan (which has moderate B) doesn't get caught here
    if B > 158 and A < 138 and L > 140:
        return "yellow"

    # Red / pink tones — true red has A strongly dominant over B.
    # Require A > 148 AND A > B to exclude warm browns where A and B are close
    if A > 148 and B < 148 and A > B:
        return "red"

    # Brown / cooked food — warm AND moderately red-shifted, but B is close
    # to or exceeds A (the warm-yellow component is significant)
    if L < 180 and A > 128 and B > 128:
        return "brown"

    return "other"

def refine_label(label, texture):
    if label == "brown":
        # Lower threshold to 10 so pale/fatty meat (less crispy texture)
        # still resolves to fried_meat rather than sauce
        if texture["complexity"] > 10:
            return "fried_meat"
        return "sauce"
    if label == "white":
        if texture["variance"] < 25:
            return "rice"
        return "cream"
    return label

MACRO_MAP = {
    "fried_meat": {"protein": 0.6,  "fat": 0.35,  "carbs": 0.05},
    "rice":       {"carbs":  0.85,  "protein": 0.1, "fat": 0.05},
    "green":      {"carbs":  0.25,  "protein": 0.35, "fat": 0.4},   # leafy veg: low carb, some fat (oil)
    "yellow":     {"carbs":  0.7,   "protein": 0.1,  "fat": 0.2},   # corn, banana, etc.
    "red":        {"protein": 0.55, "fat": 0.3,  "carbs": 0.15},    # meat/tomato
    "sauce":      {"carbs":  0.4,   "fat": 0.6,  "protein": 0.0},
    "other":      {"carbs":  0.33,  "protein": 0.33, "fat": 0.33}
}

def analyze_food(image_path):
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (512, 512))

    # FIX 2: Save the original image BEFORE normalization so the
    # visualization displays natural colors, not the CLAHE-adjusted ones.
    original_img = img.copy()

    img = normalize_lighting(img)
    fg_bgr, mask = remove_background_advanced(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    fg = cv2.cvtColor(fg_bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(fg, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    texture = calculate_texture(gray, lap, mask)
    clusters, labels_flat = extract_dominant_colors(fg, mask)
    carbs = protein = fat = 0
    breakdown = {}
    for c in clusters:
        label = classify_color_lab(c["color"])
        label = refine_label(label, texture)
        weight = MACRO_MAP.get(label, MACRO_MAP["other"])
        carbs += c["percentage"] * weight["carbs"]
        protein += c["percentage"] * weight["protein"]
        fat += c["percentage"] * weight["fat"]
        breakdown[label] = breakdown.get(label, 0) + c["percentage"]
    total = carbs + protein + fat
    if total == 0:
        carbs, protein, fat = 33.3, 33.3, 33.3
    else:
        carbs, protein, fat = [(x / total) * 100 for x in (carbs, protein, fat)]
    return {
        "carbs": round(carbs, 1),
        "protein": round(protein, 1),
        "fat": round(fat, 1),
        "breakdown": breakdown,
        "image": original_img,  # Return the untouched original for display
        "mask": mask,
        "clusters": clusters,
        "labels_flat": labels_flat,
        "texture": texture
    }

def visualize(image_path, save_path="output3.png"):
    BG      = "#18181b"
    SURFACE = "#27272a"
    TEXT    = "#fafafa"
    MUTED   = "#a1a1aa"
    MACRO_COLORS = {"Carbs": "#f59e0b", "Protein": "#f87171", "Fat": "#34d399"}

    DISPLAY_NAMES = {
        "fried_meat": "Meat",
        "rice":       "Rice",
        "cream":      "Starch",
        "white":      "Starch",
        "green":      "Vegetable",
        "yellow":     "Yellow",
        "red":        "Meat / tomato",
        "sauce":      "Sauce",
        "brown":      "Cooked food",
        "other":      "Other",
    }

    result      = analyze_food(image_path)
    img         = result["image"]
    mask        = result["mask"]
    clusters    = result["clusters"]
    labels_flat = result["labels_flat"]
    texture     = result["texture"]
    k           = len(clusters)

    # Derive centers array directly from clusters — same order, no re-run needed
    centers = np.array([c["color"] for c in clusters], dtype=np.float32)

    # ── Build per-pixel cluster map using the SAME labels from analyze_food ──
    full_labels = np.zeros(mask.shape, dtype=np.int32)
    full_labels[mask] = labels_flat + 1

    cluster_img = np.full((*img.shape[:2], 3), 30, dtype=np.uint8)  # dark bg for bg pixels
    for i in range(k):
        cluster_img[full_labels == (i + 1)] = centers[i]

    # Annotate cluster map: draw a small filled circle + label for each cluster centroid
    for i in range(k):
        region = np.argwhere(full_labels == (i + 1))
        if len(region) == 0:
            continue
        cy, cx = region.mean(axis=0).astype(int)
        lbl = classify_color_lab(clusters[i]["color"])
        lbl = refine_label(lbl, texture)
        short = DISPLAY_NAMES.get(lbl, lbl.replace("_", " ").title())
        cv2.circle(cluster_img, (cx, cy), 18, (255, 255, 255), -1)
        cv2.circle(cluster_img, (cx, cy), 18, (80, 80, 80), 2)
        cv2.putText(
            cluster_img, short[:4],
            (cx - 14, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (30, 30, 30), 1, cv2.LINE_AA,
        )

    # Resolve labels & sort clusters by percentage desc 
    annotated = []
    for i, c in enumerate(clusters):
        lbl = classify_color_lab(c["color"])
        lbl = refine_label(lbl, texture)
        display = DISPLAY_NAMES.get(lbl, lbl.replace("_", " ").title())
        annotated.append((display, c["percentage"], centers[i]))
    annotated.sort(key=lambda x: x[1], reverse=True)

    # Figure: 3 rows
    #   Row 0 (tall):  original image | cluster map
    #   Row 1 (short): 5 swatches spanning full width
    #   Row 2 (short): macro bar chart spanning full width
    fig = plt.figure(figsize=(12, 10), facecolor=BG)
    fig.suptitle("Food Macro Analysis", fontsize=17, fontweight="bold",
                 color=TEXT, y=0.98)

    gs = fig.add_gridspec(
        3, 2,
        height_ratios=[3, 1.2, 1.4],
        hspace=0.38, wspace=0.08,
        left=0.04, right=0.96, top=0.93, bottom=0.04,
    )

    ax_orig  = fig.add_subplot(gs[0, 0])
    ax_clust = fig.add_subplot(gs[0, 1])
    ax_sw    = fig.add_subplot(gs[1, :])
    ax_bar   = fig.add_subplot(gs[2, :])

    for ax in (ax_orig, ax_clust, ax_sw):
        ax.axis("off")
        ax.set_facecolor(BG)

    # Row 0: images
    ax_orig.imshow(img)
    ax_orig.set_title("Original", color=MUTED, fontsize=10, pad=5)

    ax_clust.imshow(cluster_img)
    ax_clust.set_title("Color segmentation", color=MUTED, fontsize=10, pad=5)

    # Row 1: swatches
    ax_sw.set_title("Detected ingredients", color=MUTED, fontsize=10, pad=5)
    sw = 1.0 / k
    gap = 0.012
    for i, (lbl, pct, center) in enumerate(annotated):
        x0    = i * sw + gap
        color = np.clip(center / 255.0, 0, 1)

        # swatch rectangle
        rect = mpatches.FancyBboxPatch(
            (x0, 0.18), sw - gap * 2, 0.55,
            boxstyle="round,pad=0.015",
            facecolor=color, edgecolor="#52525b", linewidth=0.8,
            transform=ax_sw.transAxes, clip_on=False,
        )
        ax_sw.add_patch(rect)

        # label above swatch
        ax_sw.text(
            x0 + (sw - gap * 2) / 2, 0.87,
            lbl, ha="center", va="bottom",
            fontsize=9, fontweight="bold", color=TEXT,
            transform=ax_sw.transAxes,
        )
        # percentage below swatch
        ax_sw.text(
            x0 + (sw - gap * 2) / 2, 0.10,
            f"{pct * 100:.1f}%", ha="center", va="top",
            fontsize=8, color=MUTED,
            transform=ax_sw.transAxes,
        )

    # Row 2: horizontal macro bar 
    ax_bar.set_facecolor(SURFACE)
    ax_bar.set_title("Macro breakdown", color=MUTED, fontsize=10, pad=5)

    categories = ["Carbs", "Protein", "Fat"]
    values     = [result["carbs"], result["protein"], result["fat"]]
    bar_h      = 0.45

    bars = ax_bar.barh(
        categories, values,
        color=[MACRO_COLORS[c] for c in categories],
        height=bar_h, edgecolor=SURFACE,
    )

    # value labels at end of each bar
    for bar, val in zip(bars, values):
        ax_bar.text(
            bar.get_width() + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center",
            color=TEXT, fontsize=11, fontweight="bold",
        )

    # subtle gridlines
    ax_bar.set_xlim(0, 108)
    ax_bar.set_facecolor(SURFACE)
    ax_bar.xaxis.set_visible(False)
    ax_bar.tick_params(axis="y", colors=TEXT, labelsize=11)
    ax_bar.spines[:].set_visible(False)
    for label in ax_bar.get_yticklabels():
        label.set_color(TEXT)
        label.set_fontweight("bold")

    ax_bar.xaxis.grid(True, color="#3f3f46", linewidth=0.5)
    ax_bar.set_axisbelow(True)

    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
    print(f"Saved → {save_path}")
    print(f"Macros  carbs={result['carbs']}%  protein={result['protein']}%  fat={result['fat']}%")
    print(f"Detected: {', '.join(f'{l} ({p*100:.1f}%)' for l,p,_ in annotated)}")

if __name__ == "__main__":
    import sys

    img = sys.argv[1] if len(sys.argv) > 1 else "kang.jpg"

    if not Path(img).exists():
        print("Image not found")
    else:
        visualize(img)