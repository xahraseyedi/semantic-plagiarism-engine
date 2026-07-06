from collections import defaultdict
from itertools import combinations


class MinHashLSH:
    def __init__(self, num_bands=16, rows_per_band=8):
        self.num_bands = num_bands
        self.rows_per_band = rows_per_band
        self.buckets = defaultdict(list)

    def _band_hash(self, band):
        return hash(tuple(band))

    def fit(self, signatures):
        self.buckets.clear()
        expected_len = self.num_bands * self.rows_per_band

        for doc_id, signature in signatures.items():
            if len(signature) != expected_len:
                raise ValueError(
                    f"Signature length must be {expected_len}, "
                    f"but got {len(signature)} for document {doc_id}"
                )

            for band_idx in range(self.num_bands):
                start = band_idx * self.rows_per_band
                end = start + self.rows_per_band
                band = signature[start:end]

                bucket_key = (band_idx, self._band_hash(band))
                self.buckets[bucket_key].append(doc_id)

    def get_candidate_pairs(self):
        candidate_pairs = set()
        for docs in self.buckets.values():
            if len(docs) > 1:
                for pair in combinations(sorted(docs), 2):
                    candidate_pairs.add(pair)
        return candidate_pairs

    def query(self, signature, doc_id=None):
        candidates = set()
        expected_len = self.num_bands * self.rows_per_band

        if len(signature) != expected_len:
            raise ValueError(
                f"Signature length must be {expected_len}, "
                f"but got {len(signature)}"
            )

        for band_idx in range(self.num_bands):
            start = band_idx * self.rows_per_band
            end = start + self.rows_per_band
            band = signature[start:end]

            bucket_key = (band_idx, self._band_hash(band))

            for doc in self.buckets.get(bucket_key, []):
                if doc != doc_id:
                    candidates.add(doc)

        return candidates

    def get_bucket_stats(self):
        total_buckets = len(self.buckets)
        non_empty_buckets = sum(1 for docs in self.buckets.values() if len(docs) > 1)
        total_candidates = len(self.get_candidate_pairs())

        return {
            'total_buckets': total_buckets,
            'non_empty_buckets': non_empty_buckets,
            'non_empty_bucket_ratio': non_empty_buckets / total_buckets if total_buckets > 0 else 0,
            'total_candidates': total_candidates
        }

    def get_reduction_ratio(self, total_docs):
        if total_docs < 2:
            return 1.0

        total_pairs = total_docs * (total_docs - 1) // 2
        candidate_pairs = len(self.get_candidate_pairs())

        return candidate_pairs / total_pairs if total_pairs > 0 else 1.0


if __name__ == "__main__":
    signatures = {
        "doc1": [1, 2, 3, 4, 10, 11, 12, 13],
        "doc2": [1, 2, 3, 4, 20, 21, 22, 23],
        "doc3": [9, 9, 9, 9, 8, 8, 8, 8],
    }

    lsh = MinHashLSH(num_bands=2, rows_per_band=4)
    lsh.fit(signatures)

    print("Candidate Pairs:", lsh.get_candidate_pairs())
    print("\nQuery for doc1:", lsh.query([1, 2, 3, 4, 10, 11, 12, 13], doc_id="doc1"))
    print("\nBucket Stats:", lsh.get_bucket_stats())
    print("\nReduction Ratio (3 docs):", lsh.get_reduction_ratio(3))