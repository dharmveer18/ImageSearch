"""
backend/test_model_logs.py
--------------------------
Diagnostic tests — no pass/fail assertions on content.
Purpose: see exactly how the model performed each search so you can
judge relevance, similarity scores, and explanation quality yourself.

Run from POC/:
    py -m pytest backend/test_model_logs.py -v -s
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    import backend.search as search
    _DB_AVAILABLE = True
    _DB_ERROR = None
except Exception as e:
    _DB_AVAILABLE = False
    _DB_ERROR = str(e)

_skip_if_no_db = unittest.skipUnless(
    _DB_AVAILABLE,
    f"ChromaDB not available — run data/ingestImages.py first. Error: {_DB_ERROR}"
)


def _log_text_search(query, results, mode):
    ef = search.collection._embedding_function
    tokens = ef._tokenizer([query])
    print(f"\n{'='*60}")
    print(f"  QUERY  : {query!r}")
    print(f"  MODE   : {mode}")
    print(f"  TOKENS : shape={tuple(tokens.shape)}  count={tokens.shape[-1]}")
    print(f"  RESULTS:")
    for rank, (uri, dist, meta, exp) in enumerate(zip(
            results["uris"][0],
            results["distances"][0],
            results["metadatas"][0],
            results["explanations"]), 1):
        similarity = round(1 - dist, 4)
        filename   = meta.get("filename") or os.path.basename(uri)
        reasons    = ", ".join(
            f"{c} ({s:.0%})" if isinstance(s, float) else c
            for c, s in exp
        )
        print(f"  [{rank}] {filename}")
        print(f"       similarity : {similarity:.2%}")
        print(f"       why chosen : {reasons}")
    print(f"{'='*60}")


def _log_image_search(image_path, results):
    print(f"\n{'='*60}")
    print(f"  QUERY  : (image)  {os.path.basename(image_path)!r}")
    print(f"  RESULTS:")
    for rank, (uri, dist, exp) in enumerate(zip(
            results["uris"][0],
            results["distances"][0],
            results["explanations"]), 1):
        similarity = round(1 - dist, 4)
        reasons    = ", ".join(
            f"{c} ({s:.0%})" if isinstance(s, float) else c
            for c, s in exp
        )
        print(f"  [{rank}] {os.path.basename(uri)}")
        print(f"       similarity : {similarity:.2%}")
        print(f"       why chosen : {reasons}")
    print(f"{'='*60}")


@_skip_if_no_db
class ModelDiagnostics(unittest.TestCase):
    
    def test_1_text_search_with_concepts(self):
        """Text query → see similarity scores + concept explanation for each result."""
        query   = "modern abstract painting"
        results = search.search_images(query, mode="CLUSTER")
        _log_text_search(query, results, mode="CLUSTER")

    def test_2_image_search(self):
        """Image query (reverse search) → see which images the model thinks are similar."""
        sample = search.collection.get(limit=1, include=["uris"])["uris"][0]
        results = search.search_by_image(sample, mode="CLUSTER")
        _log_image_search(sample, results)

    def test_3_compare_related_vs_unrelated_query(self):
        """Compare scores for an on-topic vs off-topic query to judge model sensitivity."""
        related   = search.search_images("colorful artwork",     mode="MANUAL")
        unrelated = search.search_images("quantum physics formula", mode="MANUAL")

        def top_score(r): return round(1 - r["distances"][0][0], 4)

        print(f"\n{'='*60}")
        print(f"  Related query   'colorful artwork'        → top similarity: {top_score(related):.2%}")
        print(f"  Unrelated query 'quantum physics formula' → top similarity: {top_score(unrelated):.2%}")
        print(f"  Score gap: {top_score(related) - top_score(unrelated):.2%}  (larger = model is more selective)")
        print(f"{'='*60}")

    def test_4_all_explanation_modes_side_by_side(self):
        """Same query in MANUAL / CLUSTER / BLIP — see how explanation changes."""
        query = "ceramic vase"
        print(f"\n{'='*60}")
        print(f"  QUERY: {query!r}")
        for mode in ("MANUAL", "CLUSTER", "BLIP"):
            results = search.search_images(query, mode=mode)
            exp     = results["explanations"][0]
            reasons = ", ".join(
                f"{c} ({s:.0%})" if isinstance(s, float) else c
                for c, s in exp
            )
            print(f"\n  [{mode}]  top result: {os.path.basename(results['uris'][0][0])}")
            print(f"            why chosen: {reasons}")
        print(f"{'='*60}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
