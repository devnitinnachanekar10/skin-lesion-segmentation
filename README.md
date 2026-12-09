# Skin Lesion Segmentation Pipeline

A Python pipeline for preprocessing and segmenting skin lesion images, evaluating segmentation accuracy, and inspecting boundary overlap metrics.

## Repository Structure

* `pipeline.py` — Core image preprocessing, enhancement, and lesion segmentation logic.
* `demo_evaluate.py` — Evaluation script running test cases and reporting Dice, IoU, Precision, Recall, and threshold metrics.

## Installation

Install the required Python packages:

```bash
pip install numpy opencv-python pillow matplotlib scipy
