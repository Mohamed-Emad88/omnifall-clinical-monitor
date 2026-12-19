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
- streamlit
---

# OmniFall Clinical Fall & Long-Lie Monitor (`VideoMAE-Base v2`)

An end-to-end clinical fall and post-fall **long-lie** monitoring system reproducing and extending [*OmniFall: From Staged Through Synthetic to Wild, A Unified Multi-Domain Dataset for Robust Fall Detection*](https://arxiv.org/abs/2505.19889) (Schneider et al., KIT & Mercedes-Benz Tech Innovation).

While the original OmniFall study focuses on offline multi-domain benchmarking, this project transforms the 16-class action-state taxonomy into a deployed 24/7 clinical prototype with **sliding-window inference**, **privacy-preserving anonymization**, and **real-time caregiver alerting**.

## Project Links

- **Model Weights (Hugging Face):** [Emad500/omnifall-videomae-v2](https://www.google.com/search?q=https%3A%2F%2Fhuggingface.co%2FEmad500%2Fomnifall-videomae-v2)
- **Dashboard Source Code (GitHub):** [Mohamed-Emad88/omnifall-clinical-monitor](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FMohamed-Emad88%2Fomnifall-clinical-monitor)
- **Live Clinical Dashboard (Streamlit Cloud):** [OmniFall Clinical Monitor (Live 24/7)](https://omnifall-clinical-monitor-35tk6nbztoy3qlufirwo96.streamlit.app/)

## Key Engineering Features (Beyond the Offline Benchmark)

- **16-Class Action-State Inference:** Distinguishes emergency `fall` and post-fall `fallen` states from voluntary `lie_down` and `lying` activities using `MCG-NJU/videomae-base` (86.2M parameters).
- **Clinical Long-Lie State Machine:** Tracks continuous `fallen` duration across sliding windows (`16 frames @ 7.5 fps ≈ 2.13s`) and escalates cleanly across `NORMAL ACTIVITY — SAFE`, `FALL DETECTED — MONITOR`, and `CRITICAL LONG-LIE EMERGENCY`.
- **Privacy-Preserving Anonymization:** Built-in **Privacy Blur Mode** (face detection with automatic CCTV/non-frontal Gaussian blur fallback) applied to both dashboard previews and outbound caregiver snapshots, directly addressing the privacy deployment limitation discussed in OmniFall Sec. A.2.
- **Instant Caregiver Alerting & Reporting:** Sends real-time Telegram mobile alerts containing the privacy-blurred incident snapshot, timestamp, and risk score, paired with an in-browser critical audio alarm and downloadable **HTML / JSON Clinical Incident Reports**.

## Iterative Training Setup (`OF-Synthetic`)

Trained on the synthetic domain (`OF-Syn`, 12,000 Wan 2.2 clips spanning 6 age groups, 1,000+ environments, and 30 fall mechanisms), which OmniFall demonstrated achieves the strongest single-source transfer to real-world accidents (`OF-ItW`).

| Version | Training Split (`of-syn`) | Validation Split | Epochs | Hardware | Key Outcome |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **v1 (PoC)** | 1,200 segments (7.8%) | 300 segments | 3 | Colab T4 | Val Acc `46.0%`, BAcc `33.25%` (pipeline validation) |
| **v2 (Deployed)** | **5,000 segments (32.6%)** | **600 segments** | **5** | **Colab L4** | **Fall Sensitivity `92.4%`, `Fall ∪ Fallen F1 ≈ 76.0%`** |

**v2 Hyperparameters:** Effective batch size `16` (`per_device_train_batch_size=8`, `gradient_accumulation_steps=2`), `lr=5e-5`, `warmup_steps=100`, `weight_decay=0.01`, `fp16=True`, best checkpoint selected by `balanced_accuracy`.

## Evaluation & Comparison Against the OmniFall Paper

Evaluated on **1,000 held-out `OF-Syn` test segments** (`v2`) compared against the published `OF-Syn` benchmark (Table 4 & Fig. 7 of the OmniFall paper):

| Metric | Our `VideoMAE v2` (32.6% Data) | OmniFall Paper `VMAE (Syn)` (100% Data) | Zero-Shot 8B MLLMs (Paper Fig. 7) |
| :--- | :--- | :--- | :--- |
| **Training Segments** | 5,000 | 15,344 | Zero-shot (`Qwen3-VL-8B` / `InternVL3.5-8B`) |
| **`Fall ∪ Fallen` F1** | **~76.0%** *(eval chart)* | 81.1% | — |
| **`Fall` F1** | **~68.5%** *(eval chart)* | 81.6% | — |
| **`Fallen` F1** | **~47.5%** *(eval chart)* | 66.4% | — |
| **`Fall` Sensitivity (Recall)** | **92.4%** *(exact)* | — | — |
| **`Fallen → Lying` Confusion (Lower is Better)** | **6.1%** *(exact)* | — | **88% – 97%** |

*With only one-third of the training data, `v2` achieves ~94% of the paper's combined emergency detection F1 (`Fall ∪ Fallen`) while reducing the critical `fallen → lying` confusion to **6.1%** (vs. 88%–97% for zero-shot 8B multimodal LLMs).*

### 4-Class Clinical Confusion Matrix (`v2`, Row-Normalized %)

| True \ Predicted | `fall` | `lie_down` | `fallen` | `lying` |
| :--- | :---: | :---: | :---: | :---: |
| **`fall`** | **92.4%** | 0.0% | 0.8% | 0.0% |
| **`lie_down`** | 34.8% | **57.6%** | 3.0% | 0.0% |
| **`fallen`** | 40.2% | 1.2% | **43.9%** | 6.1% |
| **`lying`** | 3.8% | 7.5% | 18.0% | **61.7%** |

### Live Zero-Shot In-the-Wild Verification

Tested live on an unseen outdoor YouTube accident clip (zero-shot domain transfer from synthetic training):
- Accurately tracked the temporal sequence **`walk` (61.5%) → `fall` (peaking at 93.7%) → `fallen` (~76%)**, triggering `CRITICAL LONG-LIE EMERGENCY` (`2.13s`, **93.9%** peak combined risk) with automated privacy-blurred Telegram alert delivery.

## Error Analysis & Future Work

- **`lie_down → fall` False Alarms (34.8%) & `fallen → fall` Overlap (40.2%):** Primarily caused by training on a 32.6% compute-constrained subset (`5,000 / 15,344` segments). Scaling training to 100% of `OF-Syn` and adding temporal smoothing across adjacent windows directly mitigates both confusions.
- **Long-Horizon Context Decay:** Because each sliding window spans `2.13s`, prolonged motionless `fallen` episodes eventually shift toward `lying` once the initial fall leaves the window—confirming the OmniFall paper's insight on the need for stateful memory / long-range temporal modeling.

## Quickstart (Run Locally)

```bash
git clone https://github.com/Mohamed-Emad88/omnifall-clinical-monitor.git
cd omnifall-clinical-monitor
pip install -r requirements.txt
streamlit run app.py
```

To enable Telegram alerts, set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` as environment variables or Streamlit secrets.

## Reference

```bibtex
@article{schneider2025omnifall,
  title={OmniFall: From Staged Through Synthetic to Wild, A Unified Multi-Domain Dataset for Robust Fall Detection},
  author={Schneider, David and others},
  journal={arXiv preprint arXiv:2505.19889},
  year={2025}
}
```
