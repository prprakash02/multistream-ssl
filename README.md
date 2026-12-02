# README

## Papers

Papers at the NeurIPS 2026 workshops. Each title links to its OpenReview page.

| Workshop | Paper |
| --- | --- |
| Robot Learning with World Models | [Latency Is Part of the World Model](https://openreview.net/forum?id=XmwVKLebA3) |
| Physical Understanding for Decision-Making | [Inter-Sensor Delay as a Learnable Physical Characteristic](https://openreview.net/forum?id=d5Qus8YBE2) |
| Physical World AI: Geometry, Characteristics, and Multimodal Sensing | [Inter-Sensor Delay as a Learnable Physical Characteristic](https://openreview.net/forum?id=v3R4e9exZg) |
| Generalization for Time Series in Tight Settings | [Self-Supervised Temporal Alignment of Multi-Sensor Time Series](https://openreview.net/forum?id=JeykJNgJn1) |
| Real-Time Multimodal Conversational AI | [Learning the Temporal Offset Between Streams](https://openreview.net/forum?id=SwueoEU2LY) |

## Install

```
pip install -r requirements.txt
```

## Run

```
python -m pipeline.train --config configs/default.yaml --device cuda
python -m pipeline.readout --config configs/default.yaml --checkpoint outputs/<run>/best.pt
```

Training writes checkpoints and `metrics.csv` to the run directory. The read-out freezes the encoders, fits
a linear probe and prints the expected offset and influence of every edge.

## Configuration

`configs/default.yaml` carries the model, objective, optimiser and evaluation settings. Streams are declared
under `model.streams`, one entry per stream naming an encoder type and its arguments.

## Data

`pipeline/download/README.md` and `pipeline/preprocess/README.md` give the expected paths and the processed
layout the loader reads.
