from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np


def load_rgb_image(image_path: str | Path) -> np.ndarray:
    """Load an image from disk and return it as an RGB uint8 array (H, W, 3)."""
    bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_binary_mask(mask_path: str | Path) -> np.ndarray:
    """Load a ground-truth mask as a boolean array (H, W)."""
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Could not load mask: {mask_path}")
    return mask > 127


def normalize_resolution_and_lighting(
    rgb: np.ndarray,
    target_size: tuple[int, int] = (512, 512),
    illumination_kernel_size: int = 51,
) -> np.ndarray:
    """
    Resize varying input resolutions to (width, height) and compensate for
    non-uniform illumination/vignetting using background estimation.
    """
    resized = cv2.resize(rgb, target_size, interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_chan = lab[:, :, 0]

    ksize = illumination_kernel_size if illumination_kernel_size % 2 == 1 else illumination_kernel_size + 1
    background = cv2.GaussianBlur(l_chan, (ksize, ksize), sigmaX=0)

    mean_l = float(np.mean(l_chan))
    corrected_l = (l_chan / np.maximum(background, 1.0)) * mean_l
    lab[:, :, 0] = np.clip(corrected_l, 0, 255)

    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def apply_clahe(
    rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE on the L channel of LAB color space to enhance local contrast."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def _fill_holes(binary_mask: np.ndarray) -> np.ndarray:
    """Fill enclosed interior holes inside a binary foreground mask."""
    h, w = binary_mask.shape
    flood = binary_mask.astype(np.uint8) * 255
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, seedPoint=(0, 0), newVal=255)
    holes = cv2.bitwise_not(flood)
    return binary_mask | (holes > 0)


def _keep_primary_lesion(binary_mask: np.ndarray, min_area_ratio: float = 0.005) -> np.ndarray:
    """Keep the dominant lesion connected component while removing tiny specks."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary_mask.astype(np.uint8), connectivity=8
    )
    if num_labels <= 1:
        return binary_mask

    total_pixels = binary_mask.size
    min_area = int(total_pixels * min_area_ratio)

    best_label = -1
    best_area = 0
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area >= min_area and area > best_area:
            best_area = area
            best_label = label_id

    if best_label == -1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_label = int(np.argmax(areas)) + 1

    return labels == best_label


def segment_lesion(
    enhanced_rgb: np.ndarray,
    blur_ksize: int = 7,
    morph_ksize: int = 7,
) -> tuple[np.ndarray, float]:
    """
    Segment lesion using smoothed grayscale + Otsu thresholding with automatic
    foreground polarity detection and morphological refinement.
    """
    gray = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2GRAY)
    bk = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    smoothed = cv2.GaussianBlur(gray, (bk, bk), sigmaX=0)

    otsu_val, _ = cv2.threshold(
        smoothed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    h, w = smoothed.shape
    border_thickness = max(4, min(h, w) // 16)
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:border_thickness, :] = True
    border_mask[-border_thickness:, :] = True
    border_mask[:, :border_thickness] = True
    border_mask[:, -border_thickness:] = True

    cy1, cy2 = h // 4, 3 * h // 4
    cx1, cx2 = w // 4, 3 * w // 4
    center_mean = float(np.mean(smoothed[cy1:cy2, cx1:cx2]))
    border_mean = float(np.mean(smoothed[border_mask]))

    if center_mean < border_mean:
        raw_fg = smoothed <= otsu_val
    else:
        raw_fg = smoothed >= otsu_val

    mk = morph_ksize if morph_ksize % 2 == 1 else morph_ksize + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (mk, mk))

    cleaned = cv2.morphologyEx(raw_fg.astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)

    refined = _keep_primary_lesion(cleaned > 0)
    refined = _fill_holes(refined)
    return refined, float(otsu_val)


def compute_segmentation_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    """Compute Dice coefficient, IoU, precision, and recall between boolean masks."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)

    tp = float(np.logical_and(pred, gt).sum())
    fp = float(np.logical_and(pred, ~gt).sum())
    fn = float(np.logical_and(~pred, gt).sum())

    iou = 1.0 if (tp + fp + fn) == 0.0 else (tp / (tp + fp + fn))
    denom_dice = (2.0 * tp) + fp + fn
    dice = 1.0 if denom_dice == 0.0 else ((2.0 * tp) / denom_dice)
    precision = 1.0 if (tp + fp) == 0.0 else (tp / (tp + fp))
    recall = 1.0 if (tp + fn) == 0.0 else (tp / (tp + fn))

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
    }


def create_overlay(rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    """Create an overlay image highlighting the segmented lesion and its boundary."""
    overlay = rgb.astype(np.float32).copy()
    color = np.array([255.0, 60.0, 60.0], dtype=np.float32)

    overlay[mask] = (1.0 - alpha) * overlay[mask] + alpha * color

    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    out_u8 = np.clip(overlay, 0, 255).astype(np.uint8)
    cv2.drawContours(out_u8, contours, contourIdx=-1, color=(0, 255, 120), thickness=2)
    return out_u8


def visualize_pipeline(
    original: np.ndarray,
    enhanced: np.ndarray,
    mask: np.ndarray,
    overlay: np.ndarray,
    metrics: dict[str, float] | None = None,
    save_path: str | Path | None = None,
    show: bool = True,
) -> None:
    """Plot original, CLAHE enhanced, segmented mask, and overlay in a single figure."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    fig.patch.set_facecolor("white")

    panels = [
        (original, "Original"),
        (enhanced, "CLAHE Enhanced"),
        (mask.astype(np.uint8) * 255, "Segmented Mask"),
        (overlay, "Overlay"),
    ]

    for ax, (img, title) in zip(axes, panels):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.axis("off")

    if metrics is not None:
        fig.suptitle(
            f"Dice: {metrics['dice']:.4f} | IoU: {metrics['iou']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | Recall: {metrics['recall']:.4f}",
            fontsize=12,
            y=0.99,
        )

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close(fig)


def run_pipeline(
    image_path: str | Path,
    mask_path: str | Path | None = None,
    target_size: tuple[int, int] = (512, 512),
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    save_viz_path: str | Path | None = None,
    show: bool = True,
) -> dict:
    """Execute the end-to-end skin lesion segmentation pipeline on one image."""
    raw_rgb = load_rgb_image(image_path)
    normalized_rgb = normalize_resolution_and_lighting(raw_rgb, target_size=target_size)
    enhanced_rgb = apply_clahe(
        normalized_rgb, clip_limit=clip_limit, tile_grid_size=tile_grid_size
    )
    pred_mask, otsu_thresh = segment_lesion(enhanced_rgb)
    overlay_rgb = create_overlay(enhanced_rgb, pred_mask)

    results: dict = {
        "image": str(image_path),
        "otsu_threshold": otsu_thresh,
        "pred_mask": pred_mask,
        "metrics": None,
    }

    if mask_path is not None:
        raw_gt = load_binary_mask(mask_path)
        gt_resized = cv2.resize(
            raw_gt.astype(np.uint8), target_size, interpolation=cv2.INTER_NEAREST
        ) > 0
        results["metrics"] = compute_segmentation_metrics(pred_mask, gt_resized)

    visualize_pipeline(
        original=normalized_rgb,
        enhanced=enhanced_rgb,
        mask=pred_mask,
        overlay=overlay_rgb,
        metrics=results["metrics"],
        save_path=save_viz_path,
        show=show,
    )
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Skin Lesion Segmentation Pipeline with CLAHE")
    parser.add_argument("image", help="Path to input dermoscopic/skin image")
    parser.add_argument("--mask", default=None, help="Optional path to ground-truth binary mask")
    parser.add_argument("--width", type=int, default=512, help="Normalized processing width")
    parser.add_argument("--height", type=int, default=512, help="Normalized processing height")
    parser.add_argument("--clip-limit", type=float, default=2.0, help="CLAHE clip limit")
    parser.add_argument("--grid", type=int, default=8, help="CLAHE tile grid size (N x N)")
    parser.add_argument("--save", default=None, help="Optional path to save 4-panel figure")
    parser.add_argument("--no-show", action="store_true", help="Do not open interactive window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    res = run_pipeline(
        image_path=args.image,
        mask_path=args.mask,
        target_size=(args.width, args.height),
        clip_limit=args.clip_limit,
        tile_grid_size=(args.grid, args.grid),
        save_viz_path=args.save,
        show=not args.no_show,
    )
    print(f"Image:          {res['image']}")
    print(f"Otsu Threshold: {res['otsu_threshold']:.2f}")
    if res["metrics"] is not None:
        m = res["metrics"]
        print(f"Dice Score:     {m['dice']:.4f}")
        print(f"IoU:            {m['iou']:.4f}")
        print(f"Precision:      {m['precision']:.4f}")
        print(f"Recall:         {m['recall']:.4f}")


if __name__ == "__main__":
    main()
