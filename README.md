# Audio Deepfake Detection — Frozen WavLM Robustness Analysis

A **Streamlit research dashboard** presenting experiments on frozen WavLM representations for audio deepfake detection, with layer-wise analysis, fusion comparisons, degradation robustness and an interactive audio-processing playground.

> **Important:** This repository contains a visualization/demo dashboard, **not** the original WavLM training or inference pipeline. The playground performs real audio processing, but its spoof scores and layer weights are **illustrative**, not predictions from a trained deepfake detector.

## Research overview

The associated study considers standardized audio clips, degradations (noise, phone quality, compression and echo), frozen WavLM features from 13 representation layers, feature caching, six fusion/classifier approaches and evaluation across three random seeds. The dashboard reports a dataset of **121,461 utterances** and cached representations with shape **(N, 13, 768)**. The underlying datasets, cached features and training scripts are **not included** here.

## Dashboard sections

1. **BDA Scale & Processing Benchmarks** — pipeline overview and scale.
2. **Layer-Wise & Fusion Analysis** — representation-layer and classifier comparisons.
3. **Robustness & Reliability Audits** — degradations and cross-domain performance.
4. **Live Audio Diagnostic Playground** — audio upload and signal-processing experiments, with clearly simulated diagnostic scores.

## Selected results presented

| Experiment | Reported EER |
|---|---:|
| Best development layer (Layer 3) | 0.512% |
| Final layer (Layer 12) | 5.339% |
| Official evaluation, fixed mean, clean-trained | 2.273% |
| Strongest reported In-the-Wild models | 19.58%–24.24% |

**EER (Equal Error Rate):** lower is better. These figures are embedded research results displayed by the dashboard; the Streamlit app does not recompute them.

## Technologies

**Python, Streamlit, Plotly, NumPy, Pandas, SoundFile, SciPy.** The research discusses pretrained WavLM, but the Streamlit app does **not** load WavLM or a trained classifier.

## Run locally

Python 3.10+ recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py` — Streamlit research dashboard and audio playground
- `requirements.txt` — application dependencies
- `README.md` — documentation
- `.gitignore` — local data, caches, environments and weights exclusions

## Limitations

- Original feature extraction, classifier training and evaluation scripts are not distributed.
- Research tables and metrics are embedded, not recomputed when the dashboard runs.
- Playground spoof scores and layer weights are simulated and **must not be used to determine whether real audio is authentic or fake**.
- Noise addition and silence trimming are real audio signal-processing operations.

## Future work

Add reproducible research notebooks and training/evaluation scripts, dataset references, dashboard screenshots, and genuine model inference once a trained and validated classifier is available.
