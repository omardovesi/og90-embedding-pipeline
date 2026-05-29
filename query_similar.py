#!/usr/bin/env python3

"""

query_similar.py — Demo: find the most similar proteins to a query sequence



Given a protein sequence, embeds it with gLM2_650M and queries the OG_prot90

Qdrant collection for the top-k nearest neighbors by cosine similarity.



Usage:

    python query_similar.py --sequence "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQALLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVPSLL"

    python query_similar.py --sequence "MKTAYIAKQRQISFVK" --top_k 10



Requirements:

    pip install torch transformers qdrant-client numpy

    Qdrant must be running locally with the og_prot90 collection loaded.

"""



import argparse

import numpy as np

import torch

from transformers import AutoModel, AutoTokenizer

from qdrant_client import QdrantClient



# ── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME      = "tattabio/gLM2_650M_embed"

COLLECTION_NAME = "og_prot90"

QDRANT_HOST     = "localhost"

QDRANT_PORT     = 6333

MAX_LENGTH      = 1024

# ─────────────────────────────────────────────────────────────────────────────





def load_model(device):

    print(f"Loading gLM2 on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    model     = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True)

    model     = model.to(device).eval()

    print("Model ready.")

    return tokenizer, model





def embed_sequence(sequence, tokenizer, model, device):

    """Embed a single protein sequence and return a normalized 512-dim vector."""

    prefixed  = "<+>" + sequence

    encodings = tokenizer(prefixed, return_tensors="pt", truncation=True,

                          max_length=MAX_LENGTH)

    encodings = {k: v.to(device) for k, v in encodings.items()}

    with torch.no_grad():

        output = model(**encodings)

    emb  = output.pooler_output.cpu().numpy()[0]

    norm = np.linalg.norm(emb) + 1e-10

    return (emb / norm).astype(np.float32)





def query_similar(sequence, top_k=5):

    device = "cuda" if torch.cuda.is_available() else "cpu"



    # Load model and embed query

    tokenizer, model = load_model(device)

    print(f"\nEmbedding query sequence ({len(sequence)} aa)...")

    query_vector = embed_sequence(sequence, tokenizer, model, device)



    # Connect to Qdrant

    client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

    total  = client.count(COLLECTION_NAME).count

    print(f"Connected to Qdrant — {total:,} vectors in '{COLLECTION_NAME}'")



    # Search

    print(f"\nSearching for top {top_k} similar sequences...\n")

    results = client.search(

        collection_name=COLLECTION_NAME,

        query_vector=query_vector.tolist(),

        limit=top_k,

        with_payload=True,

    )



    # Display results

    print(f"{'Rank':<6} {'Score':<10} {'Gene ID':<20} {'Sample Accession':<20} {'Contig'}")

    print("-" * 85)

    for rank, hit in enumerate(results, 1):

        p = hit.payload

        print(f"{rank:<6} {hit.score:<10.4f} {p.get('gene_id',''):<20} "

              f"{p.get('sample_accession',''):<20} {p.get('contig_id','')}")



    return results





if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Query OG_prot90 for similar protein sequences")

    parser.add_argument("--sequence", type=str, required=True,

                        help="Protein sequence to query (single-letter amino acid code)")

    parser.add_argument("--top_k", type=int, default=5,

                        help="Number of similar sequences to return (default: 5)")

    args = parser.parse_args()



    query_similar(args.sequence, args.top_k)
