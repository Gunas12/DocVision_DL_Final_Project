# Contribution report draft

Owner: user#1. Each member updates their own row weekly.

| Member | Module owned | Code | Report sections | Experiments | Slides | Other |
|---|---|---|---|---|---|---|
| user#1 | | | | | | |
| user#2 | Token taggers and training | Implemented the shared tagger interface with `predict()`, the LayoutLMv3 (M1), LiLT (M2) and XLM-R text-only (B2) taggers, the resumable trainer, and the training CLI with profiling, ablation switches and DocBank word-level F1. | Models and Training; Discussion and Limitations | Trained M1, M2 and B2 on CORD with three seeds each and M1 on DocBank; measured GPU memory, training speed and inference speed; re-scored the best checkpoints with the shared metrics (`runs/b2_validation.json`, `runs/m1_validation.json`, `runs/m2_validation.json`). | S5 models and baselines, S6 training and compute | Wrote `docs/compute_plan.md`; packaged the best checkpoints and run logs for the test run and the structure module. |
| user#3 | | | | | | |
| user#4 | | | | | | |
| user#5 | OCR, inference, and human review | Implemented OCR, the inference pipeline, FastAPI endpoints, the Streamlit UI, and JSONL feedback with resumable fine-tuning. | Introduction, Extraction and Human Review, CPU Deployment | Tested extraction and correction handling with synthetic receipts and aligned feedback examples. | S4 system pipeline, S11 review and retraining, S12 live demo | Documented the three-screen review workflow and demo in the UI specification. |

## Statements

One short statement per member, agreed by all members.
