#!/usr/bin/env python3

"""

embed_og90.py  —  fixed version

Key fixes vs original:

  1. Deterministic point IDs (uuid5 of raw_id) → restarts are idempotent, no duplicates

  2. Qdrant health-check with retry loop at startup → fails fast instead of silent data loss

  3. Checkpoint tracks dataset index independently of Qdrant count → no drift on restart

  4. START_OFFSET / STOP_AT let you target a specific range (e.g. fill the gap)

"""



import os, time, uuid, torch, numpy as np, logging, requests

from datasets import load_dataset

from transformers import AutoModel, AutoTokenizer

from qdrant_client import QdrantClient

from qdrant_client.models import Distance, VectorParams, PointStruct

from tqdm import tqdm



# ── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME      = "tattabio/gLM2_650M_embed"

COLLECTION_NAME = "og_prot90"

STORAGE_PATH    = "/work/pi_yingzhang_uri_edu/omar_dovesi_uri_edu/og90/qdrant"

CHECKPOINT_FILE = "/work/pi_yingzhang_uri_edu/omar_dovesi_uri_edu/og90/progress.txt"

LOG_FILE        = "/work/pi_yingzhang_uri_edu/omar_dovesi_uri_edu/og90/logs/embed.log"



MAX_LENGTH      = 1024

TOKEN_BUDGET    = 49152

INGEST_BATCH    = 256

CHECKPOINT_EVERY= 100_000

TARGET          = 85_000_000



# Range control — set these to embed only a slice of the dataset.

# START_OFFSET: skip this many sequences at the start (0 = from beginning)

# STOP_AT:      stop after this many total dataset sequences (TARGET = full run)

# For the gap fill run set: START_OFFSET=28_690_000, STOP_AT=TARGET

START_OFFSET    = 28_690_000   # ← last confirmed stored sequence

STOP_AT         = TARGET       # ← embed through end of dataset



# Qdrant health check

QDRANT_HOST     = "localhost"

QDRANT_PORT     = 6333

QDRANT_RETRIES  = 720           # wait up to ~200 s for Qdrant to start

QDRANT_RETRY_S  = 5



# Namespace for deterministic UUIDs

UUID_NAMESPACE  = uuid.UUID("a1b2c3d4-e5f6-7890-abcd-ef1234567890")

# ─────────────────────────────────────────────────────────────────────────────



logging.basicConfig(

    level=logging.INFO,

    format="%(asctime)s %(message)s",

    handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler()]

)

log = logging.getLogger(__name__)





# ── 1. Qdrant health check ────────────────────────────────────────────────────

def wait_for_qdrant():

    url = f"http://{QDRANT_HOST}:{QDRANT_PORT}/healthz"

    for attempt in range(1, QDRANT_RETRIES + 1):

        try:

            r = requests.get(url, timeout=3)

            if r.status_code == 200:

                log.info(f"Qdrant healthy after {attempt} attempt(s)")

                return

        except Exception:

            pass

        log.info(f"Waiting for Qdrant... ({attempt}/{QDRANT_RETRIES})")

        time.sleep(QDRANT_RETRY_S)

    log.error("Qdrant did not start in time — exiting")

    raise SystemExit(1)



wait_for_qdrant()





# ── 2. GPU check ──────────────────────────────────────────────────────────────

device = "cuda" if torch.cuda.is_available() else "cpu"

log.info(f"Device: {device}")

if device == "cuda":

    log.info(f"GPU : {torch.cuda.get_device_name(0)}")

    log.info(f"VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

else:

    log.error("No GPU — exiting")

    raise SystemExit(1)





# ── 3. Model ──────────────────────────────────────────────────────────────────

log.info("Loading gLM2...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

model     = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)

model     = model.to(device).eval()

log.info("Model ready")





# ── 4. Qdrant collection ──────────────────────────────────────────────────────

os.makedirs(STORAGE_PATH, exist_ok=True)

qclient = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=300)

existing = [c.name for c in qclient.get_collections().collections]

if COLLECTION_NAME not in existing:

    qclient.create_collection(

        collection_name=COLLECTION_NAME,

        vectors_config=VectorParams(size=512, distance=Distance.COSINE),

    )
    log.info("Collection created")
else:
    log.info(f"Collection exists — {qclient.count(COLLECTION_NAME).count:,} vectors")



# ── 5. Checkpoint (dataset index only, NOT Qdrant count) ──────────────────────

sequences_done = START_OFFSET

if os.path.exists(CHECKPOINT_FILE):

    with open(CHECKPOINT_FILE) as f:

        saved = int(f.read().strip())

    # Use whichever is further ahead — handles the case where you set

    # START_OFFSET manually and the checkpoint is from a previous full run.

    if saved > sequences_done:

        sequences_done = saved

        log.info(f"Checkpoint ahead of START_OFFSET — resuming from {sequences_done:,}")

    else:

        log.info(f"Using START_OFFSET — resuming from {sequences_done:,}")

else:

    log.info(f"No checkpoint — starting from {sequences_done:,}")





# ── 6. Deterministic ID from raw_id ──────────────────────────────────────────

def make_point_id(raw_id: str) -> str:

    """UUID5 of the sequence's own identifier — same input always → same UUID."""

    return str(uuid.uuid5(UUID_NAMESPACE, raw_id))





# ── 7. Batching helpers ───────────────────────────────────────────────────────

def build_length_sorted_batches(sequences, ids, token_budget=TOKEN_BUDGET,

                                max_length=MAX_LENGTH):

    clipped = [(sid, seq, min(len(seq), max_length))

               for sid, seq in zip(ids, sequences)]

    clipped.sort(key=lambda x: x[2])

    batches, cur_ids, cur_seqs, cur_max = [], [], [], 0

    for sid, seq, length in clipped:

        new_max = max(cur_max, length)

        if (len(cur_seqs) + 1) * new_max > token_budget and cur_seqs:

            batches.append((cur_ids, cur_seqs))

            cur_ids, cur_seqs, cur_max = [], [], 0

            new_max = length

        cur_ids.append(sid)

        cur_seqs.append(seq)

        cur_max = new_max

    if cur_seqs:

        batches.append((cur_ids, cur_seqs))

    return batches





def glm2_embed_batch(sequences):

    prefixed  = ["<+>" + s for s in sequences]

    encodings = tokenizer(prefixed, return_tensors="pt", padding=True,

                          truncation=True, max_length=MAX_LENGTH)

    encodings = {k: v.to(device) for k, v in encodings.items()}

    with torch.no_grad():

        output = model(**encodings)

    embs  = output.pooler_output.cpu().numpy()

    norms = np.linalg.norm(embs, axis=1, keepdims=True) + 1e-10

    return (embs / norms).astype(np.float32)





def parse_og_id(raw_id):

    p = raw_id.split("|")

    return {

        "raw_id"          : raw_id,

        "sample_accession": p[0] if len(p) > 0 else "",

        "contig_id"       : p[1] if len(p) > 1 else "",

        "gene_id"         : p[3] if len(p) > 3 else "",

        "strand"          : p[4] if len(p) > 4 else "",

        "coordinates"     : p[5] if len(p) > 5 else "",

    }





# ── 8. Token-budget calibration ───────────────────────────────────────────────

log.info("Calibrating token budget...")

_cal  = list(load_dataset("tattabio/OG_prot90", streaming=True,

                           split="train").take(500))

_seqs = [x["sequence"] for x in _cal]

_ids  = [x["id"]       for x in _cal]

best_budget, best_rate = TOKEN_BUDGET, 0

for budget in [32768, 49152, 65536, 98304]:

    try:

        _batches = build_length_sorted_batches(_seqs[:200], _ids[:200],

                                               token_budget=budget)

        _t0 = time.time()

        for _bids, _bseqs in _batches[:3]:

            _ = glm2_embed_batch(_bseqs)

        torch.cuda.synchronize()

        _rate = np.mean([len(b[1]) for b in _batches[:3]]) * 3 / (time.time() - _t0)

        log.info(f"  budget={budget} → {_rate:.0f} seq/sec")

        if _rate > best_rate:

            best_rate, best_budget = _rate, budget

    except torch.cuda.OutOfMemoryError:

        torch.cuda.empty_cache()

        log.info(f"  budget={budget} → OOM")

        break

TOKEN_BUDGET = best_budget

remaining    = STOP_AT - sequences_done

log.info(f"TOKEN_BUDGET={TOKEN_BUDGET} → {best_rate:.0f} seq/sec → "

         f"ETA {remaining/best_rate/3600:.1f}h for {remaining:,} sequences")





# ── 9. Ingest helper with Qdrant liveness re-check ───────────────────────────

def safe_upsert(points, retries=5, backoff=10):

    """Upsert with retries — if Qdrant goes down mid-run, wait for it."""

    for attempt in range(retries):

        try:

            qclient.upsert(collection_name=COLLECTION_NAME,

                           points=points, wait=True)

            return len(points)

        except Exception as e:

            log.warning(f"Upsert failed (attempt {attempt+1}/{retries}): {e}")

            if attempt < retries - 1:

                # Check if Qdrant is still alive before retrying

                try:

                    wait_for_qdrant()

                except SystemExit:

                    log.error("Qdrant unrecoverable — giving up on this batch")

                    return 0

                time.sleep(backoff * (attempt + 1))

    log.error(f"Permanently failed to upsert {len(points)} points")

    return 0





# ── 10. Main loop ─────────────────────────────────────────────────────────────

log.info("Starting main loop...")

ds = load_dataset("tattabio/OG_prot90", streaming=True, split="train")

if sequences_done > 0:

    log.info(f"Skipping first {sequences_done:,} sequences...")

    ds = ds.skip(sequences_done)



WINDOW       = 10_000

window_seqs  = []

window_ids   = []

total_done   = sequences_done

total_stored = 0

failed       = 0

start        = time.time()



with tqdm(total=STOP_AT, initial=sequences_done, desc="Embedding", unit="seq") as pbar:

    for row in ds:

        if total_done >= STOP_AT:

            break



        window_seqs.append(row["sequence"])

        window_ids.append(row["id"])



        if len(window_seqs) < WINDOW:

            continue



        batches    = build_length_sorted_batches(window_seqs, window_ids)

        points_buf = []



        for batch_ids, batch_seqs in batches:

            try:

                embs = glm2_embed_batch(batch_seqs)

                for raw_id, emb in zip(batch_ids, embs):

                    points_buf.append(PointStruct(

                        id=make_point_id(raw_id),   # ← deterministic UUID

                        vector=emb.tolist(),

                        payload=parse_og_id(raw_id)

                    ))

            except torch.cuda.OutOfMemoryError:

                torch.cuda.empty_cache()

                log.warning("OOM — falling back to bs=1")

                for sid, seq in zip(batch_ids, batch_seqs):

                    try:

                        emb = glm2_embed_batch([seq])[0]

                        points_buf.append(PointStruct(

                            id=make_point_id(sid),

                            vector=emb.tolist(),

                            payload=parse_og_id(sid)

                        ))

                    except Exception as e:

                        log.error(f"Failed: {sid} — {e}")

                        failed += 1

            except Exception as e:

                log.error(f"Batch error: {e}")

                failed += len(batch_ids)



        for i in range(0, len(points_buf), INGEST_BATCH):

            stored = safe_upsert(points_buf[i:i + INGEST_BATCH])

            total_stored += stored

            if stored == 0:

                failed += len(points_buf[i:i + INGEST_BATCH])



        total_done  += WINDOW

        window_seqs  = []

        window_ids   = []

        pbar.update(WINDOW)



        elapsed = time.time() - start

        rate    = (total_done - sequences_done) / elapsed

        eta_hr  = (STOP_AT - total_done) / rate / 3600 if rate > 0 else 0

        pbar.set_postfix({"seq/s": f"{rate:.0f}", "ETA": f"{eta_hr:.1f}h",

                          "stored": f"{total_stored:,}", "failed": failed})



        if total_done % CHECKPOINT_EVERY < WINDOW:

            with open(CHECKPOINT_FILE, "w") as f:

                f.write(str(total_done))

            qdrant_count = qclient.count(COLLECTION_NAME).count

            log.info(f"Checkpoint: {total_done:,} done | "

                     f"{total_stored:,} stored this run | "

                     f"{qdrant_count:,} total in Qdrant")



    # Final partial window

    if window_seqs and total_done < STOP_AT:

        batches    = build_length_sorted_batches(window_seqs, window_ids)

        points_buf = []

        for batch_ids, batch_seqs in batches:

            try:

                embs = glm2_embed_batch(batch_seqs)

                for raw_id, emb in zip(batch_ids, embs):

                    points_buf.append(PointStruct(

                        id=make_point_id(raw_id),

                        vector=emb.tolist(),

                        payload=parse_og_id(raw_id)

                    ))

            except Exception:

                failed += len(batch_seqs)

        for i in range(0, len(points_buf), INGEST_BATCH):

            safe_upsert(points_buf[i:i + INGEST_BATCH])



with open(CHECKPOINT_FILE, "w") as f:

    f.write(str(total_done))



elapsed_total = time.time() - start

final_count   = qclient.count(COLLECTION_NAME).count

log.info("=" * 60)

log.info(f"Done. Dataset index: {total_done:,} | "

         f"Stored this run: {total_stored:,} | Failed: {failed:,}")

log.info(f"Total in Qdrant: {final_count:,}")

log.info(f"Time: {elapsed_total/3600:.2f}h | "

         f"Throughput: {(total_done - sequences_done)/elapsed_total:.0f} seq/sec")
