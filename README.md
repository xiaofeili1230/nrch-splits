[README.md](https://github.com/user-attachments/files/35753688/README.md)
# nrch-splits# NRCH — Exact Dataset Split Indices

Deterministic, machine-readable train / query / database partitions used in the
NRCH cross-modal hashing experiments (MS COCO, MIRFlickr-25K, NUS-WIDE), released
to make the reported results fully reproducible.

## Contents

```
nrch-splits-repo/
├── data/
│   ├── coco_splits.json            # MS COCO,        123,287 total / 5,000 query / 118,287 database / 10,000 train
│   ├── mirflickr25k_splits.json   # MIRFlickr-25K,  20,015 total / 2,000 query / 18,015 database / 10,000 train
│   ├── nuswide_splits.json        # NUS-WIDE,      195,834 total / 2,100 query / 193,734 database / 10,500 train
│   └── splits_manifest.json       # counts, id_source, per-list SHA-256, seeds, RNG, numpy version
├── nrch_a_split_indices.py        # generator / self-verification script (Scheme A + splits)
└── split_indices.zip              # packaged archive (same files, for MDPI Supplementary Materials)
```

## Reproduction protocol

- **Split seed:** `42` (`numpy.random.RandomState`, MT19937; legacy-stable across
  NumPy versions).
- **Evaluation run seeds:** `(42, 123, 2024)`; reported mean ± std are over these
  three runs, for both NRCH and every re-evaluated baseline.
- **Disjointness:** `query ∩ database = ∅`, `train ⊂ database`,
  `query ∩ train = ∅` (verified for every dataset; see `splits_manifest.json`).
- **ID space per dataset** (see `protocol_notes` in each `*_splits.json`):
  - **MS COCO:** real COCO `image_id` from `captions_train2017.json` ∪
    `captions_val2017.json` (123,287 unique images); image-level partition applied
    before caption expansion (5 captions/image).
  - **MIRFlickr-25K:** 0-based row index within the cleaned 20,015 valid
    image–text pairs (DCMH protocol; rows with both non-empty labels and tags).
  - **NUS-WIDE:** 0-based row index within the 195,834 valid images selected from
    the 21 most frequent concepts.

## JSON schema (each `*_splits.json`)

| Field | Meaning |
|---|---|
| `dataset`, `dataset_key` | Display name and internal key |
| `split_seed`, `rng_algorithm`, `evaluation_run_seeds` | RNG configuration |
| `id_source` | `external_canonical_sample_ids` (real sample IDs, not synthetic) |
| `counts` | `total / query / database / train` |
| `query_ids`, `database_ids`, `train_ids` | Exact index lists |
| `protocol_notes` | Partition level and text representation |
| `sha256` | Per-list checksum for integrity verification |

## Verify

```bash
python nrch_a_split_indices.py --mode test
# re-export and self-check against the shipped IDs:
python nrch_a_split_indices.py --mode export-splits \
    --output-dir ./recheck \
    --coco-ids data/coco_splits.json \
    --mirflickr-ids data/mirflickr25k_splits.json \
    --nuswide-ids data/nuswide_splits.json
```

## Citing

If you use these splits, please cite the associated NRCH paper.
