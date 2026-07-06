import math
import hashlib
from collections import Counter


class SimHashProcessor:
    def __init__(self):
        self.document_frequencies = {}
        self.total_documents = 0

    def fit_idf(self, corpus_tokens):
        if not corpus_tokens:
            return
        self.total_documents = len(corpus_tokens)
        self.document_frequencies = Counter()

        for tokens in corpus_tokens:
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self.document_frequencies[token] += 1

    def _get_tf_idf_weights(self, tokens):
        if not tokens:
            return {}

        tf_counts = Counter(tokens)
        total_terms = len(tokens)
        weights = {}

        for token, count in tf_counts.items():
            tf = count / total_terms
            df = self.document_frequencies.get(token, 1)
            idf = math.log(self.total_documents / df) if self.total_documents > 0 else 1.0
            weights[token] = tf * idf

        return weights

    def _hash_token(self, token):
        
        sha_hash = hashlib.sha256(token.encode('utf-8')).hexdigest()
        return int(sha_hash[:16], 16)

    def generate_simhash(self, tokens):
        weights = self._get_tf_idf_weights(tokens)

        v = [0.0] * 64

        for token, weight in weights.items():
            token_hash = self._hash_token(token)

            for i in range(64):
                bit = (token_hash >> i) & 1
                if bit == 1:
                    v[i] += weight
                else:
                    v[i] -= weight

        fingerprint = 0
        for i in range(64):
            if v[i] > 0:
                fingerprint |= (1 << i)

        return fingerprint


def hamming_distance(hash1, hash2):
    x = hash1 ^ hash2
    return bin(x).count('1')


# test
if __name__ == "__main__":
    doc1 = ["hello", "world", "this", "is", "a", "test"]
    doc2 = ["hello", "world", "this", "is", "another", "test"]
    doc3 = ["data", "mining", "project", "plagiarism", "engine"]

    processor = SimHashProcessor()
    processor.fit_idf([doc1, doc2, doc3])

    hash1 = processor.generate_simhash(doc1)
    hash2 = processor.generate_simhash(doc2)
    hash3 = processor.generate_simhash(doc3)

    print(f"Hash 1 (Doc1): {bin(hash1)}")
    print(f"Hash 2 (Doc2): {bin(hash2)}")

    print(f"Hamming Distance (Doc1 vs Doc2 - Similar): {hamming_distance(hash1, hash2)}")
    print(f"Hamming Distance (Doc1 vs Doc3 - Different): {hamming_distance(hash1, hash3)}")