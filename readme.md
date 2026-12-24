---
license: mit
base_model: MCG-NJU/videomae-base
datasets:
- simplexsigil2/omnifall
pipeline_tag: video-classification
tags:
- fall-detection
- videomae
- omnifall
- long-lie
- clinical-ai
- onnx
- streamlit
---

# OmniFall-Care: Clinical Fall & Long-Lie Monitor (`VideoMAE-Base Run 2`)

An end-to-end 16-class fall detection and clinical monitoring system built on the synthetic `OF-Syn` split of [*OmniFall: From Staged Through Synthetic to Wild, A Unified Multi-Domain Dataset for Robust Fall Detection*](https://arxiv.org/abs/2505.19889) (Schneider et al., 2026).

While the original OmniFall study focuses on offline multi-domain benchmarking, *OmniFall-Care* transforms the 16-class action-state taxonomy into a deployed clinical prototype featuring **sliding-window inference**, a **configurable long-lie finite state machine (FSM)**, **ONNX INT8 edge export**, **privacy-preserving face blurring**, and **automated Telegram caregiver alerting**.

*(Note: The Hugging Face repository suffix `v2` denotes fine-tuning **Run 2** of standard `VideoMAE-base`, not VideoMAE-v2.)*

## Project Links

- **Live Clinical Dashboard (Streamlit Cloud):** [omnifall-clinical-monitor](https://omnifall-clinical-monitor-35tk6nbztoy3qlufirwo96.streamlit.app)
- **Model Weights (Hugging Face):** [Emad500/omnifall-videomae-v2](https://huggingface.co/Emad500/omnifall-videomae-v2)
- **Source Code (GitHub):** [Mohamed-Emad88/omnifall-clinical-monitor](https://github.com/Mohamed-Emad88/omnifall-clinical-monitor)

## Key Engineering Features

- **16-Class Action-State Inference:** Separates active impact (`fall`), post-fall immobilization (`fallen`), intentional descent (`lie_down`), and voluntary resting (`lying`) using `MCG-NJU/videomae-base` (`86.24M` parameters).
- **Long-Lie Finite State Machine (FSM):** Tracks consecutive `fallen` duration across sliding windows (`16 frames @ 7.5 fps ≈ 2.13 s`, default stride `1.00 s`, threshold `τ_LL = 1.5 s`) with three states: `SAFE` (`NORMAL`), `WARNING` (`FALL_IMPACT`), and `CRITICAL` (`CRITICAL_LONG_LIE`).
- **Privacy-Preserving Anonymization:** Built-in Haar-cascade face blurring with an automatic full-frame fallback applied prior to outbound caregiver snapshots.
- **Automated Caregiver Alerting:** Dispatches Telegram alerts containing the anonymized incident snapshot, timestamp, and emergency risk score.
- **Edge-Ready Compression:** Exports PyTorch FP32 weights to ONNX FP32 and **ONNX INT8** dynamic quantization, reducing model footprint by **73.4%** with **98.0%** prediction agreement.

## Training Configuration (`OF-Syn` Subset Protocol)

Both local models were trained and evaluated under a matched subset protocol of **5,000 training clips** (32.6% of `OF-Syn` train), **600 validation clips**, and **1,000 test clips** (51.9% of `OF-Syn` test).

- **VideoMAE-base (Run 2):** `VideoMAEForVideoClassification` (`86.24M` params, 12 layers, 12 heads, hidden 768, `16×224×224` input), **5 epochs**, effective batch size **16** (`per_device_train_batch_size=8`, `gradient_accumulation_steps=2`), `lr=5e-5`, `weight_decay=0.01`, `warmup_steps=100`, `fp16=True`, `adamw_torch_fused`, `seed=42`, best checkpoint selected by `balanced_accuracy`.
- **R3D-18 Baseline:** `torchvision.models.video.r3d_18` (`KINETICS400_V1`, `33.17M` params, `16×112×112` input), **5 epochs**, effective batch size **16**, `lr=3e-4`, `seed=42` on NVIDIA L4 GPU (`72.4 min`).

## Quantitative Evaluation

### 16-Class & Clinical Comparison (`OF-Syn`, 1,000 Test Clips)

| Model | Train / Test Clips | 16-Cl. Acc | Bal. Acc | Macro-F1 | `fall` F1 | `fallen` F1 | `fall ∪ fallen` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **R3D-18 Baseline** (`KINETICS400_V1`) | 5,000 / 1,000 | 67.2% | 44.9% | 44.3% | 65.3% | 41.4% | 73.9% |
| **VideoMAE-base (Run 2)** | 5,000 / 1,000 | **68.7%** | **46.4%** | **44.7%** | **68.3%** | **47.4%** | **75.9%** |
| *OmniFall Ref. VideoMAE (arXiv:2505.19889)* | *15,344 / 1,928* | *81.4%* | *59.0%* | *60.5%* | *81.6%* | *66.4%* | *81.1%* |

*(Note: Comparison against the published 100%-data OmniFall reference suggests headroom from additional data, though test sets and training settings differ.)*

### 4-Class Clinical Confusion Matrix (`Run 2`, Row-Normalized %)

| True \ Predicted | `fall` | `lie_down` | `fallen` | `lying` |
| :--- | :---: | :---: | :---: | :---: |
| **`fall`** | **92.4%** | 0.0% | 0.8% | 0.0% |
| **`lie_down`** | 34.8% | **57.6%** | 3.0% | 0.0% |
| **`fallen`** | 40.2% | 1.2% | **43.9%** | 6.1% |
| **`lying`** | 3.8% | 7.5% | 18.0% | **61.7%** |

### ONNX INT8 Edge Optimization (300 `OF-Syn` Test Clips, Colab CPU)

| Format | Size (MB) | Colab CPU Latency (ms) | Clip Ratio | 16-Cl. Acc | Fall F1 | Union F1 | PyTorch Agr. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch FP32 | 329.1 | `8785.9 ± 3498.6` | `0.24×` | 67.0% | 68.0% | 77.0% | 100.0% |
| ONNX FP32 | 333.8 | `8283.9 ± 1347.5` | `0.26×` | 67.0% | 68.0% | 77.0% | 100.0% |
| **ONNX INT8** | **87.6 (-73.4%)** | **`7534.8 ± 1595.9` (-14.2%\*)** | **`0.28×`** | **66.7%** | **67.9%** | **76.3%** | **98.0%** |

*\*Mean Colab CPU latency shift lies within run-to-run standard deviations and is a mean difference only rather than a statistically conclusive speedup.*

### Prototype Demonstrations (Streamlit Cloud CPU)

- **Voluntary Lying (`ofsyn_test_voluntary_lying.mp4`):** `SAFE`, 0/4 fall windows, `6.9%` peak risk, `1268 ms/window`, no alert sent.
- **Synthetic Fall (`ofsyn_test_fall_longlie.mp4`):** `WARNING`, 1/4 fall windows, `77.7%` peak risk, `1529 ms/window`, blurred Telegram alert sent.
- **Zero-Shot URFD (`fall-29-cam0.mp4`, depth+RGB composite):** `WARNING`, 1/2 fall windows, `88.1%` peak risk, `1336 ms/window`, blurred Telegram alert sent.

## Known Limitations

- **Hardware-Dependent Real-Time Throughput:** NVIDIA L4 GPU inference runs in `55.78 ± 1.89 ms` (real-time). On Streamlit Cloud CPU, average latency is `1268–1529 ms` per `2.13 s` window—continuous live streaming with stride `1.00 s` requires stride `≥ 1.6 s` or GPU acceleration.
- **Short-Clip `CRITICAL_LONG_LIE` Validation:** Tested fall clips were brief (3–5 s total), yielding `WARNING` rather than `CRITICAL_LONG_LIE`; longer post-fall sequences (`≥ 5 s`) are required for full escalation validation.
- **Privacy Blurring Strength:** Mild Gaussian blur can leave facial features partially recognizable in high-resolution frames; stronger pixelation or pose-skeleton rendering is recommended.
- **URFD Input Format:** Qualitative sim-to-real testing used a side-by-side depth+RGB composite frame; RGB-only evaluation across all 70 URFD sequences is planned as future work.

## Quickstart (Run Locally)

```bash
git clone [https://github.com/Mohamed-Emad88/omnifall-clinical-monitor.git](https://github.com/Mohamed-Emad88/omnifall-clinical-monitor.git)
cd omnifall-clinical-monitor
pip install -r requirements.txt
streamlit run app.py
