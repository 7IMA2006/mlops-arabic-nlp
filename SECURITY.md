# Serving and model security

Experimental local classifier, not an audited service. `/predict` requires `X-API-Key` matching `ENLP_API_KEY`. Missing server key fails closed with 503, invalid client key returns 401. Text is bounded to 1..4000 characters. Application validation is not an HTTP body-size or rate-limit defense; use a TLS reverse proxy with those controls before any network deployment. Shared key is not tenant isolation.

`/health` attempts to load the model and returns 503 if unavailable, without exposing local paths. It proves loading, not quality, fairness, latency or correctness. Loaded models are cached per process; restart after a reviewed model update. Do not replace artifacts while serving. Only load trusted joblib artifacts: pickle-based formats can execute code. No untrusted model uploads are supported.

Prediction confidence is logistic-regression output, not calibrated likelihood of correctness. The seed model is not suitable for consequential decisions. External-corpus experiment is not promoted; data provenance and domain limits remain in the evaluation notes. No personally identifying text should be added to logs or public issues.
