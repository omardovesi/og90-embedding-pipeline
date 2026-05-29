# OG_prot90 Protein Embedding Pipeline



Large-scale protein sequence embedding pipeline built to embed 85 million sequences from the [OG_prot90 dataset](https://huggingface.co/datasets/tattabio/OG_prot90) using the [gLM2_650M](https://huggingface.co/tattabio/gLM2_650M_embed) genomic language model, stored in a Qdrant vector database for downstream similarity search.



## Overview



| | |

|---|---|

| **Dataset** | tattabio/OG_prot90 — 85M prokaryotic protein sequences |

| **Model** | gLM2_650M_embed (genomic language model, 512-dim embeddings) |

| **Vector DB** | Qdrant (cosine similarity) |

| **Infrastructure** | SLURM HPC cluster + NVIDIA A100 80GB GPU |

| **Scale** | 85,000,000 embeddings, ~62GB on disk |



## Pipeline Design



- **Deterministic point IDs** — each sequence is assigned a UUID derived from its own identifier via `uuid5`, making the pipeline fully idempotent. Restarting never creates duplicates.

- **Length-sorted dynamic batching** — sequences are sorted by length and packed into token-budget-constrained batches, maximizing GPU utilization without OOM errors.

- **Automatic token budget calibration** — benchmarks multiple batch sizes at startup and selects the fastest configuration for the available GPU.

- **Qdrant health check with retry loop** — waits for Qdrant to be ready before starting, and retries failed upserts with exponential backoff. Prevents silent data loss if the DB goes down mid-run.

- **Robust checkpointing** — tracks dataset index independently of Qdrant's vector count, so restarts resume from the correct position without drift.

- **Range control** — `START_OFFSET` and `STOP_AT` parameters allow targeting specific slices of the dataset, enabling gap fills after partial failures.



## Files



```

embed_og90.py       # Main embedding pipeline

submit_embed.sh     # SLURM job submission script

```



## Usage



Submit the embedding job to SLURM:

```bash

sbatch submit_embed.sh

```



Monitor progress:

```bash

tail -f /path/to/logs/embed.log

```



To embed a specific range (e.g. fill a gap):

```python

# In embed_og90.py

START_OFFSET = 28_690_000   # start sequence index

STOP_AT      = 58_800_000   # end sequence index

```



## Results



- **85M protein sequences** embedded at ~500 seq/sec on an A100 80GB

- **512-dimensional** normalized embeddings stored with full sequence metadata (sample accession, contig ID, gene ID, strand, coordinates)

- Collection queryable via Qdrant's REST or gRPC API for nearest-neighbor protein search
