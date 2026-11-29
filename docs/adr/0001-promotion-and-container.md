# ADR 0001: usable interface before promotion, no hidden deployment

Status: accepted, operational 0.2.

Decision: promotion validates an actual one-row probability call, including finite values, shape and normalization, before replacing serving bytes. Model load repeats that check before health succeeds. A candidate with correct class names and callable predict_proba can still be unusable; it must not replace an active file or become healthy. This is interface smoke, not semantic model quality or safe deserialization. joblib remains executable and only trusted local files may enter this path.

Container: remove build-time training. Never auto-promote at service start. New images intentionally return model-unavailable until an operator mounts an explicitly trusted serving model. A separate network-disabled CI container smoke trains authored seed, asserts health503 before/after training, explicitly demo-promotes, then checks health200/prediction/hash/metrics. This smoke grants no real deployment authority. No external translation corpus or derived model is packaged because its rights remain unresolved.

Limits: tiny authored seed is not independent language quality validation. Cached model only changes on process restart. One-row smoke cannot establish all input-domain behavior. Mutable base/dependency ranges are not hermetic. No signed model provenance, production release service or independent security audit is claimed.
