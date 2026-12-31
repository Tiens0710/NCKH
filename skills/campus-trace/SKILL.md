---
name: campus-trace
description: Use when working on the Campus Trace (NCKH) camera research project, including RF-DETR People/Face/Color, SVD or SVR continual learning, SCHP and clothing CNNs, Kaggle training or benchmarks, checkpoints, multicamera worker, or GitHub/Vercel demo troubleshooting.
---

# Campus Trace

Work from the NCKH repository (normally D:/NCKH). Verify the live code, dataset, selected checkpoint and run before interpreting results or changing the pipeline. Distinguish measured evidence from planned experiments. Follow the user's requested action and epoch count.

## Locate the relevant implementation

- Training notebooks and source generators: `notebooks/`, particularly `notebooks/README.md`, `prw_pdestre_prepare.py`, `prw_pdestre_train.py`, `rfdetr_domain_sequence.py`, `rfdetr_svr_stage2.py`.
- Clothing: `prepare_cfpd_color.py`, `train_cfpd_schp_cnn.py`, `train_cfpd_predicted_color.py` and their corresponding notebooks under `notebooks/`.
- Campus inference: `backend/multicam/pipeline.py`, `adapters.py`, `clothing.py`, `association.py`, `remote_worker.py`, `backend/ai/clothing/clothing_colors.py`, `notebooks/workers/build_public_demo_worker.py`.
- UI and API: `frontend/`, `supabase/`, `docs/REALTIME.md`, `docs/FINAL_WEB_SPEC.md`.
- Research PDFs: `output/pdf/campus-trace-papers/`; evidence and prior experiments: `docs/clothing-segmentation-research.md`, `docs/person-detection-research.md`, `outputs/`. Check files exist and are current.
- For model lineage, metrics and Kaggle commands, read [experiment-protocol.md](experiment-protocol.md). For deployment and video, read [worker.md](worker.md).

## Task workflow

1. Identify requested notebook/run version, source dataset, intended task (detection, parsing, color classification, tracking or identity verification), and exact checkpoint. Inspect executable cells and generated notebook, not just its Markdown heading.
2. For changes, reuse the actual project entry point, make the smallest relevant correction and synchronize source with generated notebook. Validate dataset/weights, compile cells and run a focused smoke test including real data when available. Report what CPU tests cover and what requires GPU.
3. For a requested Kaggle run, use CLI/API, without computer use. Verify referenced input versions and files before consuming GPU. Check the actual version status, log and outputs after pushing. If a live draft owns the weights, preserve it and use an authorized export or an additional cell in that same draft. Never silently substitute another pretrained model or restart training to fill missing weights.
4. Keep a reproducible manifest (dataset/splits, classes, checkpoint filename/hash/source version, settings, best epoch and validation criterion). For completion, verify expected artifacts are present, nonempty and loadable as applicable.
5. Compare on the same held-out samples, matching rules and thresholds. Produce graphs only from recorded metrics. State if the result uses ground-truth boxes or masks, or if video samples lack annotations.
6. When both web and inference changes are requested, trace video upload/job/worker/result/display and test actual outputs. Deploy only where requested; protect ongoing sessions, credentials and existing uncommitted work.

## Research and reporting

Read the original paper, especially dataset, training, method, losses, evaluation, limitations and reported metric definitions. Map each step to actual local code. Explicitly identify any substitutions or omissions; a fine-tuned SCHP checkpoint is not a reproduction of the paper's self-correction algorithm. Claims must match measured artifacts. Avoid choosing a method only because its published score is high or its training loss looks smooth.

Respond in Vietnamese by default. Send the requested chart or file as an actual accessible artifact and identify run/version. If waiting, state current status and whether training has started. Explain remaining blockers concretely.
