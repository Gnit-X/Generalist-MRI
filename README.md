# Solving 3D Brain MRI Tasks Out of the Box with a Frozen Multimodal Language Model

## Overview

We show that a frozen generalist multimodal language model can solve 3D brain MRI segmentation and classification out of the box, without task-specific training, labeled examples, or external medical predictors.

Given a 3D MRI volume and a Python interpreter, the model independently synthesizes case-specific image-processing programs at test time, combining visual inspection, quantitative measurements, and iterative verification.

Across nine public brain MRI benchmarks, this zero-shot approach ranked first on five tasks and achieved a whole-tumor Dice of 0.9036 on an external postoperative glioma cohort without contrast-enhanced MRI. Our analyses further reveal that fine-grained tissue differentiation remains a major challenge and motivate an adaptive harness that reduces unnecessary computation while enabling targeted error correction.

This repository provides the core implementation of the MRI sandbox and adaptive harness, with representative examples for segmentation and classification.

## Framework

![Generalist-MRI pipeline for 3D MRI analysis with a frozen multimodal model and adaptive verification](assets/pipeline.png)

An adaptive harness is enabled by default to selectively verify and refine predictions based on case-specific evidence.

## Installation

Run from the repository root on a Linux host with Python 3.10 or later and Docker.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[api]'
docker build -t generalist-mri-worker:local .
cp .env.example .env
```

Set `OPENAI_API_KEY` and `OPENAI_MODEL` in `.env`. Choose a Responses API model that supports images and function calls.

## Quick Start

The two examples take JSON objects mapping modality names to local 3D NIfTI files. Relative paths are relative to the JSON file. Choose a new output directory on a local Linux filesystem and use inputs authorized for transfer to the model provider.

**BraTS-PED segmentation.** Save `{"T1":"t1.nii.gz","T1CE":"t1ce.nii.gz","T2":"t2.nii.gz","FLAIR":"flair.nii.gz"}` as `brats-ped.json`.

```bash
generalist-mri brats-ped --inputs brats-ped.json \
  --output-dir /tmp/brats-ped-run --allow-external-data
```

The final mask is written to `/tmp/brats-ped-run/case-001/seg.nii.gz` on the T1 reference grid.

**OASIS-1 classification.** Save `{"T1":"t1.nii.gz"}` as `oasis1.json`.

```bash
generalist-mri oasis1 --inputs oasis1.json \
  --output-dir /tmp/oasis1-run --allow-external-data
```

The final label and score are written to `/tmp/oasis1-run/case-001/prediction.json`. If classification fails explicitly, the file records the error with a null label and score, and the command exits with status 2.

Add `--no-harness` to run the independent solver. Use `--prepare-only` to validate inputs locally before inference.

## Citation

```bibtex
@misc{generalistMRI,
  title = {Solving 3D Brain MRI Tasks Out of the Box with a Frozen Multimodal Language Model}
}
```
