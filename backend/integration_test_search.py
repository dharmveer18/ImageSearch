"""
backend/integration_test_search.py
------------------------------------
Integration tests for search.py against the real ChromaDB.
Requires the DB to be populated (run data/ingestImages.py first).

Run from POC/:
    py -m pytest backend/integration_test_search.py -v -s   # -s to see print output

Test philosophy:
  Every test prints its INPUT and the RESULTS it got, so failures are
  self-diagnosing — you can see exactly what the model returned.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Guard: skip all tests if the DB/collection is not available
try:
    import backend.search as search
    _DB_AVAILABLE = True
    _DB_ERROR = None
except Exception as e:
    _DB_AVAILABLE = False
    _DB_ERROR = str(e)

_skip_if_no_db = unittest.skipUnless(
    _DB_AVAILABLE,
    f"ChromaDB collection not available — run data/ingestImages.py first. Error: {_DB_ERROR}"
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _scores(results):
    return [round(1 - d, 4) for d in results["distances"][0]]

def _filenames(results):
    return [os.path.basename(u) for u in results["uris"][0]]

def _token_info(query):
    """Return (token_ids_shape, token_count) for the given text query."""
    ef = search.collection._embedding_function
    tokens = ef._tokenizer([query])             # returns a tensor
    return tuple(tokens.shape), int(tokens.shape[-1])

def _print_text_result(query, results):
    shape, n_tokens = _token_info(query)
    print(f"\n  INPUT (text)  : {query!r}")
    print(f"  TOKENS        : shape={shape}  non-padding={int((results is not None))}")
    filenames = _filenames(results) if results else []
    scores    = _scores(results)    if results else []
    for rank, (fn, sc) in enumerate(zip(filenames, scores), 1):
        print(f"  [{rank}] {fn}  →  similarity {sc:.2%}")

def _print_image_result(image_path, results):
    print(f"\n  INPUT (image) : {os.path.basename(image_path)!r}")
    for rank, (fn, sc) in enumerate(zip(_filenames(results), _scores(results)), 1):
        print(f"  [{rank}] {fn}  →  similarity {sc:.2%}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Sanity
# ─────────────────────────────────────────────────────────────────────────────

@_skip_if_no_db
@unittest.skip("temporary skip")
class TestDBConnection(unittest.TestCase):

    def test_collection_has_images(self):
        count = search.collection.count()
        print(f"\n  DB image count : {count}")
        self.assertGreater(count, 0, "DB is empty — run data/ingestImages.py first")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Input types  (text / image / numeric / special-char / empty)
# ─────────────────────────────────────────────────────────────────────────────

@_skip_if_no_db
class TestInputTypes(unittest.TestCase):
    """Every test prints INPUT + TOKENS + RESULTS so failures are self-diagnosing."""

    # ── Text inputs ───────────────────────────────────────────────────────────

    def test_text_single_word(self):
        query = "vase"
        results = search.search_images(query)
        _print_text_result(query, results)
        self.assertIsNotNone(results)
        self.assertEqual(len(results["uris"][0]), 3)

    def test_text_multi_word(self):
        query = "abstract colorful painting"
        results = search.search_images(query)
        _print_text_result(query, results)
        self.assertIsNotNone(results)

    def test_text_long_phrase(self):
        query = "oil painting of a ceramic vase on a wooden table with soft lighting"
        results = search.search_images(query)
        _print_text_result(query, results)
        self.assertIsNotNone(results)

    def test_text_uppercase(self):
        query_low = "abstract art"
        query_up  = "ABSTRACT ART"
        r_low = search.search_images(query_low)
        r_up  = search.search_images(query_up)
        _print_text_result(query_low, r_low)
        _print_text_result(query_up,  r_up)
        print(f"  Same top result: {_filenames(r_low)[0] == _filenames(r_up)[0]}")
        self.assertEqual(_filenames(r_low), _filenames(r_up),
                         "Case should not change ranked results")

    def test_text_with_extra_whitespace(self):
        query = "  modern   art  "
        results = search.search_images(query)
        _print_text_result(query, results)
        self.assertIsNotNone(results, "Extra whitespace should still return results")

    # ── Image input (reverse image search) ───────────────────────────────────

    def test_image_query_first_db_image(self):
        """Use the first image stored in the DB as the query."""
        sample = search.collection.get(limit=1, include=["uris"])["uris"][0]
        print(f"\n  INPUT (image) : {os.path.basename(sample)!r}")
        results = search.search_by_image(sample)
        _print_image_result(sample, results)
        self.assertIsNotNone(results)
        self.assertEqual(len(results["uris"][0]), 3)
        # Top result should NOT be the query image itself (it was excluded by ChromaDB)
        # but if it is included, similarity should be very high
        top_score = _scores(results)[0]
        print(f"  Top similarity : {top_score:.2%}")
        self.assertGreater(top_score, 0.5,
                           "An image queried against itself should have very high similarity")

    def test_image_query_returns_explanations(self):
        """Image query should produce explanations just like text query."""
        sample = search.collection.get(limit=1, include=["uris"])["uris"][0]
        results = search.search_by_image(sample, mode="MANUAL")
        _print_image_result(sample, results)
        self.assertIn("explanations", results)
        exp = results["explanations"][0]
        self.assertIsInstance(exp, list)
        self.assertGreater(len(exp), 0)
        concept, score = exp[0]
        print(f"  Top concept    : {concept!r}  ({score:.2%})")

    # ── Numeric input ─────────────────────────────────────────────────────────

    def test_text_numeric_string(self):
        """A number — model will still embed it and return nearest images."""
        query = "42"
        results = search.search_images(query)
        _print_text_result(query, results)
        self.assertIsNotNone(results, "Numeric string should still return results")

    def test_text_year(self):
        query = "2024"
        results = search.search_images(query)
        _print_text_result(query, results)
        self.assertIsNotNone(results)

    # ── Special character / edge-case inputs ─────────────────────────────────

    def test_text_special_chars(self):
        """Punctuation-only query — should embed and return results, not crash."""
        query = "!!?? ---"
        results = search.search_images(query)
        _print_text_result(query, results)
        self.assertIsNotNone(results)

    def test_text_emoji(self):
        query = "🎨 🖼️ painting"
        results = search.search_images(query)
        _print_text_result(query, results)
        self.assertIsNotNone(results)

    def test_text_mixed_language(self):
        """Non-English text — SigLIP handles multilingual to varying degrees."""
        query = "pintura abstracta"          # Spanish: abstract painting
        results = search.search_images(query)
        _print_text_result(query, results)
        self.assertIsNotNone(results)

    def test_empty_string_returns_none(self):
        """Empty / whitespace-only queries must return None gracefully."""
        for bad in ["", "   ", "\t"]:
            result = search.search_images(bad)
            print(f"\n  INPUT (empty) : {bad!r}  →  {result}")
            self.assertIsNone(result, f"Expected None for empty query {bad!r}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Query content — prints what was found for known collection topics
# ─────────────────────────────────────────────────────────────────────────────

@_skip_if_no_db
class TestQueryContent(unittest.TestCase):
    """Diagnostic: shows what the model returns for each topic query."""

    def _run(self, query):
        results = search.search_images(query)
        _print_text_result(query, results)
        self.assertIsNotNone(results)
        self.assertGreater(_scores(results)[0], 0.0, f"Got zero similarity for '{query}'")
        return results

    def test_abstract_art(self):
        self._run("abstract art")

    def test_colorful(self):
        self._run("colorful")

    def test_minimalist(self):
        self._run("minimalist")

    def test_ceramic_vase(self):
        self._run("ceramic vase")

    def test_architecture(self):
        self._run("building architecture")

    def test_still_life(self):
        self._run("still life")

    def test_unrelated_query(self):
        """A totally unrelated query still returns results (k-NN always fires)."""
        results = self._run("quantum physics formula")
        scores = _scores(results)
        print(f"  ↳ scores for off-topic query: {scores}  (expected low)")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Explanation modes — prints what each mode says about the top result
# ─────────────────────────────────────────────────────────────────────────────

@_skip_if_no_db
class TestExplanationModes(unittest.TestCase):

    def _run_mode(self, query, mode):
        results = search.search_images(query, mode=mode)
        exp = results["explanations"][0]
        print(f"\n  INPUT : {query!r}   MODE: {mode}")
        for concept, score in exp:
            score_str = f"{score:.2%}" if isinstance(score, float) else str(score)
            print(f"    {concept}  ({score_str})")
        return exp

    def test_manual_mode(self):
        exp = self._run_mode("painting", "MANUAL")
        self.assertIsInstance(exp[0][0], str)
        self.assertIsInstance(exp[0][1], float)

    def test_cluster_mode(self):
        exp = self._run_mode("painting", "CLUSTER")
        self.assertGreater(len(exp), 0)

    def test_blip_mode_graceful(self):
        """BLIP mode returns caption or a clear fallback — never crashes."""
        exp = self._run_mode("painting", "BLIP")
        self.assertIsInstance(exp, list)
        self.assertGreater(len(exp), 0)

    def test_all_modes_same_ranking(self):
        """Explanation mode must not affect which images are returned."""
        manual  = search.search_images("vase", mode="MANUAL")
        cluster = search.search_images("vase", mode="CLUSTER")
        blip    = search.search_images("vase", mode="BLIP")
        print(f"\n  MANUAL  uris: {_filenames(manual)}")
        print(f"  CLUSTER uris: {_filenames(cluster)}")
        print(f"  BLIP    uris: {_filenames(blip)}")
        self.assertEqual(manual["uris"][0], cluster["uris"][0])
        self.assertEqual(manual["uris"][0], blip["uris"][0])


# ─────────────────────────────────────────────────────────────────────────────
# 5. Metadata integrity
# ─────────────────────────────────────────────────────────────────────────────

@_skip_if_no_db
class TestMetadata(unittest.TestCase):

    def test_metadata_has_path(self):
        results = search.search_images("abstract")
        for meta in results["metadatas"][0]:
            print(f"\n  metadata keys : {list(meta.keys())}")
            self.assertIn("path", meta)
            filename = meta.get("filename") or os.path.basename(meta["path"])
            self.assertTrue(filename, "Could not determine filename from metadata")

    def test_uris_point_to_existing_files(self):
        results = search.search_images("painting")
        for uri in results["uris"][0]:
            exists = os.path.exists(uri)
            print(f"\n  URI exists={exists} : {uri}")
            self.assertTrue(exists, f"Image path does not exist: {uri}")

    def test_filenames_are_supported_image_types(self):
        results = search.search_images("art")
        for uri in results["uris"][0]:
            ok = uri.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
            print(f"\n  {os.path.basename(uri)}  →  supported={ok}")
            self.assertTrue(ok, f"Unexpected file type: {uri}")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main(verbosity=2)



# ─────────────────────────────────────────────────────────────────────────────
# 2. Core query scenarios (based on your actual image collection)
# ─────────────────────────────────────────────────────────────────────────────

@_skip_if_no_db
class TestQueryScenarios(unittest.TestCase):

    def _assert_valid_results(self, results, query):
        self.assertIsNotNone(results, f"Got None for query: '{query}'")
        self.assertIn("uris", results)
        self.assertIn("distances", results)
        self.assertIn("explanations", results)
        self.assertEqual(len(results["uris"][0]), 3)

    # ── Queries that match your collection well ───────────────────────────────

    def test_abstract_art(self):
        """Most images are abstract/modern art — should return high scores."""
        results = search.search_images("abstract art")
        self._assert_valid_results(results, "abstract art")
        scores = _scores(results)
        print(f"\n  abstract art → {list(zip(_filenames(results), scores))}")
        self.assertGreater(scores[0], 0.1, "Top result should have meaningful similarity")

    def test_modern_painting(self):
        results = search.search_images("modern painting")
        self._assert_valid_results(results, "modern painting")
        scores = _scores(results)
        print(f"\n  modern painting → {list(zip(_filenames(results), scores))}")
        self.assertGreater(scores[0], 0.1)

    def test_ceramic_vase(self):
        """Cluster 0 contains ceramics/vase images."""
        results = search.search_images("ceramic vase")
        self._assert_valid_results(results, "ceramic vase")
        print(f"\n  ceramic vase → {_filenames(results)}")

    def test_architecture_building(self):
        """Cluster 3 is architecture/buildings."""
        results = search.search_images("building architecture")
        self._assert_valid_results(results, "building architecture")
        print(f"\n  building architecture → {_filenames(results)}")

    def test_minimalist(self):
        results = search.search_images("minimalist")
        self._assert_valid_results(results, "minimalist")
        print(f"\n  minimalist → {_filenames(results)}")

    def test_colorful(self):
        results = search.search_images("colorful")
        self._assert_valid_results(results, "colorful")
        print(f"\n  colorful → {_filenames(results)}")

    def test_still_life(self):
        results = search.search_images("still life")
        self._assert_valid_results(results, "still life")
        print(f"\n  still life → {_filenames(results)}")

    # ── Edge case: query with no close match ─────────────────────────────────

    def test_unrelated_query_still_returns_results(self):
        """Even a bad query should return 3 results (nearest neighbours)."""
        results = search.search_images("quantum physics formula")
        self._assert_valid_results(results, "quantum physics formula")
        scores = _scores(results)
        print(f"\n  quantum physics → scores {scores}")

    def test_single_word(self):
        results = search.search_images("vase")
        self._assert_valid_results(results, "vase")

    def test_multi_word_phrase(self):
        results = search.search_images("oil painting on canvas")
        self._assert_valid_results(results, "oil painting on canvas")

    def test_lowercase_and_uppercase_same_results(self):
        lower = search.search_images("abstract art")
        upper = search.search_images("ABSTRACT ART")
        self.assertEqual(_filenames(lower), _filenames(upper),
                         "Case should not affect results")

    def test_extra_whitespace_query(self):
        results = search.search_images("  modern  art  ")
        self._assert_valid_results(results, "  modern  art  ")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Result ordering and scoring
# ─────────────────────────────────────────────────────────────────────────────

@_skip_if_no_db
class TestResultOrdering(unittest.TestCase):

    def test_results_ordered_by_similarity_descending(self):
        results = search.search_images("painting")
        scores = _scores(results)
        self.assertEqual(scores, sorted(scores, reverse=True),
                         "Results must be ordered best-first")

    def test_similarity_scores_between_0_and_1(self):
        results = search.search_images("abstract")
        for score in _scores(results):
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_top_result_better_than_last(self):
        results = search.search_images("ceramics")
        scores = _scores(results)
        self.assertGreaterEqual(scores[0], scores[-1])


# ─────────────────────────────────────────────────────────────────────────────
# 4. Explanation modes
# ─────────────────────────────────────────────────────────────────────────────

@_skip_if_no_db
class TestExplanationModes(unittest.TestCase):

    def _first_explanation(self, query, mode):
        results = search.search_images(query, mode=mode)
        return results["explanations"][0]

    def test_manual_mode_returns_explanation(self):
        exp = self._first_explanation("painting", "MANUAL")
        self.assertIsInstance(exp, list)
        self.assertGreater(len(exp), 0)
        concept, score = exp[0]
        self.assertIsInstance(concept, str)
        self.assertIsInstance(score, float)

    def test_cluster_mode_returns_explanation(self):
        exp = self._first_explanation("painting", "CLUSTER")
        self.assertIsInstance(exp, list)
        self.assertGreater(len(exp), 0)

    def deftest_blip_mode_without_captions_returns_fallback(self):
        """If BLIP labels haven't been generated yet, should return fallback message."""
        results = search.search_images("painting", mode="BLIP")
        exp = results["explanations"][0]
        # Either has a real caption or the fallback message
        self.assertIsInstance(exp, list)
        self.assertGreater(len(exp), 0)

    def test_all_modes_return_same_top_image(self):
        """All explanation modes should return the same ranked images."""
        manual  = search.search_images("vase", mode="MANUAL")
        cluster = search.search_images("vase", mode="CLUSTER")
        blip    = search.search_images("vase", mode="BLIP")
        self.assertEqual(manual["uris"][0], cluster["uris"][0])
        self.assertEqual(manual["uris"][0], blip["uris"][0])


# ─────────────────────────────────────────────────────────────────────────────
# 5. Metadata integrity
# ─────────────────────────────────────────────────────────────────────────────

@_skip_if_no_db
class TestMetadata(unittest.TestCase):

    def test_metadata_has_expected_keys(self):
        results = search.search_images("abstract")
        for meta in results["metadatas"][0]:
            self.assertIn("path", meta)
            # filename may be stored explicitly or derivable from path
            filename = meta.get("filename") or os.path.basename(meta["path"])
            self.assertTrue(filename, "Could not determine filename from metadata")

    def test_uris_are_valid_paths(self):
        results = search.search_images("painting")
        for uri in results["uris"][0]:
            self.assertTrue(os.path.exists(uri), f"Image path does not exist: {uri}")

    def test_filenames_are_jpg(self):
        results = search.search_images("art")
        for uri in results["uris"][0]:
            self.assertTrue(
                uri.lower().endswith((".jpg", ".jpeg", ".png", ".webp")),
                f"Unexpected file type: {uri}"
            )


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    unittest.main(verbosity=2)
