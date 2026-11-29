# MLOps Arabic NLP

An end-to-end, open-source **MLOps system**: an Egyptian Arabic dialect classifier with tracked training, an API, and a drift monitor. Everything runs locally with free tools.

Built as a hands-on ML engineering portfolio project by [Ebrahim Fathy](https://github.com/7IMA2006).

## What it does

Classifies Arabic text as **Egyptian dialect** or **Modern Standard Arabic**:

```bash
curl -X POST localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"text": "ازيك يا معلم عامل ايه"}'
# {"label":"egyptian","confidence":0.76,"probabilities":{"egyptian":0.76,"msa":0.24}}
```

## Architecture

```
data/seed/train.csv  (committed seed: 100 labelled sentences)
        |
        v
  training pipeline        TF-IDF (word 1-2 + char 3-5) + LogisticRegression
        |                  5-fold stratified CV
        v
  MLflow tracking          params, metrics, model artifact per run
        |                  (sqlite backend, `mlflow ui` to browse)
        v
  models/candidates/<run_id>/model.joblib
        |
        +--> FastAPI serving (/predict, /health)
        |
        +--> drift monitor (PSI on char n-gram distributions)
```

## Stack (100% free)

| Piece | Tool |
| --- | --- |
| Model | scikit-learn (TF-IDF + LogisticRegression) |
| Experiment tracking | MLflow (local sqlite backend) |
| Serving | FastAPI + Uvicorn |
| Drift monitoring | PSI over character n-gram frequencies |
| CI/CD | GitHub Actions (train -> test -> upload MLflow runs) |
| Packaging | Docker |

## Quickstart

```bash
make setup
make train    # trains, logs to MLflow, saves models/candidates/<run_id>/model.joblib
make serve    # API on http://localhost:8000 (docs at /docs)
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs
```

## Current metrics (seed dataset)

- 5-fold CV accuracy: **0.81**, F1 (egyptian): **0.81**
- The seed set is 100 hand-written labelled sentences for pipeline development.
  For production accuracy, plug in a real corpus (e.g. QADI, ArSarcasm) via
  `python -m egyptian_nlp.train --dataset your_data.csv` - the pipeline is unchanged.

## Drift monitoring

```bash
make monitor CSV=new_batch.csv
```

Computes PSI between the training distribution and a new batch of texts:
`stable` (<0.1), `watch` (0.1-0.25), `drift` (>0.25, exits non-zero for CI gates).

## Roadmap

- [ ] Train on QADI dataset (540k dialect tweets) behind the same pipeline
- [x] Explicit offline candidate promotion, with checksum and atomic local replacement
- [ ] Evidently HTML drift reports
- [ ] Retraining GitHub Action on a schedule with data validation gate
- [ ] ONNX export for faster inference

## License

MIT - see [LICENSE](LICENSE).

## Registry, monitoring and retraining

Training now registers a version under `egyptian-dialect-classifier` in the local MLflow registry. Candidate registration does not promote it to production. Run `PYTHONPATH=src python scripts/evidently_report.py --current data/seed/train.csv` for an actual Evidently HTML/JSON report over character count, word count and question-mark frequency. These proxy features do not measure model accuracy or semantic drift. The PSI monitor is separate.

The manually triggered `Retrain candidate` GitHub Action trains, registers, runs quality tests and exports candidate artifacts and monitoring reports. It does not deploy a model automatically. The same commands were run locally; the manual hosted retraining workflow has not been triggered.

Data limitation: the committed dataset remains 100 authored seed examples. The 0.81 cross-validation result is a development result on that seed set, after model selection, not an unbiased held-out production score. Larger external corpora require checking provenance, licensing, duplicate groups and split leakage before integration. No external benchmark claim is made.

## External held-out experiment, not a promoted model

A fixed-model experiment on 18,250 external Egyptian/MSA parallel pairs now uses connected-pair grouping, normalized deduplication, ambiguous-label removal and separate train/dev/test splits. It measured test macro F1 **0.95859** on 2,704 held-out sentences. This is one translation corpus, not cross-domain validation, and may measure translation style. Publisher licenses are declared MIT/upstream Apache-2.0, but original collection and translation authorship remain unverified. No source sentences are redistributed, no model was promoted, and no commercial rights clearance is claimed. Read `docs/EXTERNAL_EVALUATION.md` before citing the number. The 100-row seed result remains a different experiment.

## Training input contract and reproducibility

Training now rejects missing/blank/oversized text, unknown labels, conflicting labels for normalized text, single-class inputs and fewer than two unique examples per class. Normalized duplicate text is collapsed before cross-validation, preventing identical records from inflating fold metrics. This is not near-duplicate/author/topic leakage detection. Dataset SHA-256, seed and effective feature/C settings are logged to MLflow.

`build_pipeline(max_features, c)` previously accepted parameters but ignored them. It now applies and validates them. Defaults remain the earlier effective 4,000 word + 6,000 character features and C=2.0, so prior external experiment settings are unchanged. Regression tests check actual estimator parameters and malformed datasets. Sixteen local tests pass. Existing model-quality numbers remain development evidence, not business-domain validation or deployment approval.

## Serving access and readiness update

Set `ENLP_API_KEY` and send it as `X-API-Key` for prediction. No-key examples from earlier revisions now need that header. Health returns 503 if the model cannot load instead of claiming success without checking. Requests are bounded to 4000 characters; bind to loopback and read `SECURITY.md`. Joblib artifacts must be trusted, and model cache changes need a process restart. 19 local tests pass, including no-key rejection and unavailable-model readiness.

## Candidate isolation and explicit local promotion

Training previously wrote the same local `models/model.joblib` that a restarted API reads. Registry registration was not promotion, but this file path could still silently change the next startup model. Training now writes `models/candidates/<MLflow-run-id>/model.joblib` and a checksum/data/metrics manifest. It never replaces the serving file. A new checkout therefore has no ready serving model until an operator approves a candidate and promotes it:

```bash
make train
# Review independent evaluation, license scope and the candidate manifest first.
# Stop the API, then use the exact candidate directory printed by training:
PYTHONPATH=src python -m egyptian_nlp.promote models/candidates/EXACT_RUN_ID
make serve
```

Promotion validates manifest checksum, labels and basic model interface, then publishes the exact checked bytes using a same-filesystem temporary file and atomic replacement. Failed replacement preserves the old serving file; candidates remain for manual rollback using the same command. Restart is mandatory because serving caches the loaded model. This is local operator-controlled publication, not a registry staging workflow or proof of model quality. No automatic score threshold grants approval. `joblib` can execute code when loaded: only promote files you trust, never arbitrary downloaded models. Hashes detect accidental mismatch, not a malicious model plus matching manifest. Atomic replacement does not claim power-loss durability, concurrent-operator coordination or distributed rollout. The API is unavailable until the first explicit promotion, by design.

### Inference integrity

Direct Python and HTTP inference both reject blank or normalization-empty inputs and enforce 4,000 characters. Model loading validates the expected two labels/interface, and inference rejects nonfinite, out-of-range, malformed or non-normalized probability rows instead of returning plausible invalid output. API model failures return a generic 503. Responses include the SHA-256 of the exact bytes loaded by this process, not a later replacement file; first load is guarded across threads. Restart is still required for promotion. The historical `confidence` field is a model probability, **not calibrated correctness**. There is no supported unknown-dialect class or out-of-domain rejection: arbitrary valid text can still receive a high score. A model hash is provenance, not authentication or a quality guarantee.

`GET /metrics` uses the same `ENLP_API_KEY` as predictions and fails closed without it. Per-process Prometheus text exposes request/status counts and summed HTTP duration with a fixed route set (unknown paths collapse to `other`). It stores no request text, URLs/query strings, API keys, predictions, probability values or model hashes in metric labels. Counters reset on restart; this is not durable tracing, a latency percentile or an SLO. A scrape sees its own request only on the next scrape. Upstream server/access logging must be configured separately if URLs contain private values.

Monitor inputs now reject empty/missing/blank/nonfinite-as-text batches rather than turning nulls into a literal `nan` string in proxy features. PSI rejects undefined count vectors. If a current batch has no n-grams in the reference vocabulary, the CLI emits `status=insufficient_overlap`, `psi=null` and exit code 3, not a finite drift score; ordinary heuristic drift remains exit 2. PSI thresholds are illustrative, not calibrated accuracy alerts. Partial unseen vocabulary is still omitted by the reference vectorizer, so this monitor can miss meaningful shifts and cannot certify stable prediction quality. Both monitoring scripts share input validation; no label column is required for the current batch.

## Operational release 0.2

Promotion/load now smoke an actual finite normalized probability call before active replacement/healthy status. A right-label, callable but broken candidate is rejected without overwriting active bytes. This is interface verification, not model quality approval or safe joblib execution. Strict extra-input/numeric contracts and Unicode-key mismatch handling also fail closed.

Container no longer trains during build or silently deploys at startup: mount an explicitly trusted serving `model.joblib` under `/tmp/models` (or set `ENLP_MODEL_DIR` to the mounted directory). Default health503 is intentional until a usable model is present. Set `ENLP_API_KEY` for protected requests. Only authored seed enters the image; external corpus rights remain unresolved. CI separately runs `docker run --rm --network none --read-only --tmpfs /tmp:rw,nosuid,size=768m -e ENLP_API_KEY=container-demo-only IMAGE python /app/scripts/container_smoke.py`, explicitly checking 503 before/after training then 200 after **demo-only** promotion and loaded hash/prediction/metrics. No local Docker daemon was available; hosted container CI is the executable check. See [ADR](docs/adr/0001-promotion-and-container.md) and SECURITY.md; no production or independent evaluation claim.
