import random
import hashlib


class MinHash:
    def __init__(self, num_perm=128, seed=42):

        self.num_perm = num_perm
        self.seed = seed
        random.seed(seed)

        self.a = [random.randint(1, 2 ** 32 - 1) for _ in range(num_perm)]
        self.b = [random.randint(0, 2 ** 32 - 1) for _ in range(num_perm)]
        self.M = 2 ** 32 - 1

    def _hash_shingle(self, shingle, a, b):

        shingle_hash = int(hashlib.sha256(shingle.encode('utf-8')).hexdigest()[:16], 16)
        return (a * shingle_hash + b) % self.M

    def fit_transform(self, shingles_dict):

        signatures = {}

        for doc_id, shingles in shingles_dict.items():
            signatures[doc_id] = self._compute_signature(shingles)

        return signatures

    def _compute_signature(self, shingles):

        signature = [float('inf')] * self.num_perm

        for shingle in shingles:
            for i in range(self.num_perm):
                hash_value = self._hash_shingle(shingle, self.a[i], self.b[i])
                if hash_value < signature[i]:
                    signature[i] = hash_value

        return signature

    def similarity(self, sig1, sig2):

        if len(sig1) != len(sig2):
            raise ValueError("Signatures must have the same length")

        equal_count = sum(1 for i in range(len(sig1)) if sig1[i] == sig2[i])
        return equal_count / len(sig1)

    def batch_similarity(self, signatures):

        doc_ids = list(signatures.keys())
        similarities = {}

        for i in range(len(doc_ids)):
            for j in range(i + 1, len(doc_ids)):
                doc1 = doc_ids[i]
                doc2 = doc_ids[j]
                sim = self.similarity(signatures[doc1], signatures[doc2])
                similarities[(doc1, doc2)] = sim

        return similarities


# Test
if __name__ == "__main__":
    doc1_shingles = {"hello world", "world this", "this is", "is a", "a test"}
    doc2_shingles = {"hello world", "world this", "this is", "is another", "another test"}
    doc3_shingles = {"data mining", "mining project", "project plagiarism", "plagiarism engine"}

    shingles_dict = {
        "doc1": doc1_shingles,
        "doc2": doc2_shingles,
        "doc3": doc3_shingles
    }

    minhash = MinHash(num_perm=128)


    signatures = minhash.fit_transform(shingles_dict)


    similarities = minhash.batch_similarity(signatures)

    print("MinHash Signatures:")
    for doc_id, sig in signatures.items():
        print(f"  {doc_id}: {sig[:10]}... (length: {len(sig)})")

    print("\nPairwise Similarities:")
    for (doc1, doc2), sim in similarities.items():
        print(f"  {doc1} vs {doc2}: {sim:.4f}")