from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from pipeline import run_pipeline


def generate_synthetic_cases(out_dir: Path) -> list[tuple[Path, Path]]:
    """Create three varied synthetic test images and ground-truth masks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cases: list[tuple[Path, Path]] = []

    h1, w1 = 480, 640
    yy1, xx1 = np.mgrid[0:h1, 0:w1].astype(np.float32)
    lighting1 = 0.65 + 0.45 * (xx1 / w1)
    skin1 = np.stack([205.0, 162.0, 142.0], axis=-1) * lighting1[..., None]
    gt1 = ((xx1 - 310.0) / 95.0) ** 2 + ((yy1 - 245.0) / 72.0) ** 2 <= 1.0
    lesion1 = np.where(gt1[..., None], skin1 * 0.45 + np.array([45.0, 22.0, 18.0]), skin1)
    img1_p = out_dir / "case1_lighting_img.png"
    msk1_p = out_dir / "case1_lighting_mask.png"
    cv2.imwrite(str(img1_p), cv2.cvtColor(np.clip(lesion1, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(msk1_p), (gt1.astype(np.uint8) * 255))
    cases.append((img1_p, msk1_p))

    h2, w2 = 800, 800
    yy2, xx2 = np.mgrid[0:h2, 0:w2].astype(np.float32)
    radial_vignette = 1.0 - 0.25 * (((xx2 - w2 / 2) ** 2 + (yy2 - h2 / 2) ** 2) / ((w2 / 2) ** 2))
    skin2 = np.stack([212.0, 170.0, 150.0], axis=-1) * radial_vignette[..., None]
    theta = np.arctan2(yy2 - 410.0, xx2 - 390.0)
    radius_mod = 120.0 + 18.0 * np.sin(3.0 * theta) + 10.0 * np.cos(5.0 * theta)
    gt2 = ((xx2 - 390.0) ** 2 + (yy2 - 410.0) ** 2) <= radius_mod ** 2
    lesion2 = np.where(gt2[..., None], skin2 * 0.68, skin2)
    rng = np.random.default_rng(12)
    lesion2 = np.clip(lesion2 + rng.normal(0, 4.0, size=lesion2.shape), 0, 255)
    img2_p = out_dir / "case2_irregular_img.png"
    msk2_p = out_dir / "case2_irregular_mask.png"
    cv2.imwrite(str(img2_p), cv2.cvtColor(lesion2.astype(np.uint8), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(msk2_p), (gt2.astype(np.uint8) * 255))
    cases.append((img2_p, msk2_p))

    h3, w3 = 520, 400
    yy3, xx3 = np.mgrid[0:h3, 0:w3].astype(np.float32)
    lighting3 = 0.55 + 0.30 * (yy3 / h3)
    skin3 = np.stack([195.0, 150.0, 132.0], axis=-1) * lighting3[..., None]
    lobe_a = ((xx3 - 185.0) / 55.0) ** 2 + ((yy3 - 230.0) / 50.0) ** 2 <= 1.0
    lobe_b = ((xx3 - 235.0) / 48.0) ** 2 + ((yy3 - 275.0) / 45.0) ** 2 <= 1.0
    gt3 = lobe_a | lobe_b
    lesion3 = np.where(gt3[..., None], skin3 * 0.52, skin3)
    img3_p = out_dir / "case3_dim_lobes_img.png"
    msk3_p = out_dir / "case3_dim_lobes_mask.png"
    cv2.imwrite(str(img3_p), cv2.cvtColor(np.clip(lesion3, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(msk3_p), (gt3.astype(np.uint8) * 255))
    cases.append((img3_p, msk3_p))

    return cases


def main() -> None:
    out_dir = Path("sample_lesions")
    cases = generate_synthetic_cases(out_dir)

    print(f"{'Case':<26} {'Dice':>8} {'IoU':>8} {'Prec':>8} {'Rec':>8} {'Otsu':>7}")
    print("-" * 73)

    dices, ious = [], []
    for img_p, msk_p in cases:
        viz_p = out_dir / f"{img_p.stem}_panel.png"
        res = run_pipeline(
            image_path=img_p,
            mask_path=msk_p,
            save_viz_path=viz_p,
            show=False,
        )
        m = res["metrics"]
        dices.append(m["dice"])
        ious.append(m["iou"])
        print(
            f"{img_p.name:<26} {m['dice']:>8.4f} {m['iou']:>8.4f} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f} {res['otsu_threshold']:>7.1f}"
        )

    print("-" * 73)
    print(f"{'Mean':<26} {np.mean(dices):>8.4f} {np.mean(ious):>8.4f}")


if __name__ == "__main__":
    main()
