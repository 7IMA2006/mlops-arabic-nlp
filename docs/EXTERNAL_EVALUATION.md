# External parallel-corpus evaluation

This experiment does not replace or promote the serving model. It is separate from the 100-sentence authored seed exercise. The model configuration was fixed before this experiment. No tuning was performed on dev or test.

## Sources and provenance caveat

Downloaded a pinned revision of:
https://huggingface.co/datasets/AdhamAshraf/egyptian-2-arabic

Revision: `7bcf9addf4dc8c57c6d45764dac712d49b1e1deb`

The publisher declares MIT and says Egyptian text derives from:
https://huggingface.co/datasets/Abdalrahmankamel/Egyption_2_English

The upstream card declares Apache-2.0. Neither card explains original text collection in enough detail to independently verify all rights, speaker consent or source diversity. The MSA side is an added translation whose human/model authorship and quality-control process are not stated. We preserve this gap rather than certify the dataset as fully cleared or human-annotated. Do not redistribute sentences from this experiment; obtain legal/provenance review before commercial use. Repository MIT applies only to code.

The alternative `drelhaj/Arabic-Dialects` was not used: its card declares CC-BY-4.0 in metadata but restricts research use in the body. That conflict remains unresolved.

## Leakage controls

Normalize Unicode, remove Arabic diacritics and tatweel, remove non-word separators. Union-find groups all pairs connected by either normalized side. Remove ambiguous cross-label texts, then deduplicate. Split connected groups with fixed random seeds into approximately 80/10/10 train/dev/test. A paired translation and its counterpart cannot land in different splits. Hash-only split manifests are committed so the experiment is auditable without publishing sentences.

No claim is made that normalization catches near-duplicates, author leakage, topical leakage or translation templates. This is a held-out split within one external corpus, NOT independent cross-domain validation. The high score may reflect translation style. It does not establish performance on Egyptian messages, social-media text, mixed dialects or code-switching.

## Measured run

- Raw parallel pairs: 18,250.
- Retained unique unambiguous sentences: 27,399.
- Train: 21,994. Dev: 2,701. Test: 2,704.
- Fixed TF-IDF word/character features + logistic regression.
- Test accuracy: 0.95895. Test macro F1: 0.95859.
- Test confusion matrix in label order Egyptian/MSA: `[[1170,60],[51,1423]]`.

These are experiment results, not a production metric. No external data was incorporated into the serving artifact or promoted in MLflow. Exact metrics and split hashes are in `evidence/parallel-corpus/`.

```bash
PYTHONPATH=src python scripts/evaluate_parallel_corpus.py --source /path/to/egyptian-2-arabic.csv
```

A fresh independently collected, rights-cleared and human-reviewed test set remains a release requirement. Do not change the fixed model after looking at this test score and continue calling that score untouched.
