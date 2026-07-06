import re
from typing import List, Set, Optional


class Preprocessor:

    def __init__(self, n_gram_size: int = 3, use_stopwords: bool = True, custom_stopwords: Optional[Set[str]] = None):
        self.n_gram_size = n_gram_size
        self.use_stopwords = use_stopwords

        self.stopwords = {
            'a', 'an', 'the',  
            'i', 'you', 'he', 'she', 'it', 'we', 'they',  
            'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'her', 'our', 'their',
            'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being',  
            'have', 'has', 'had',  
            'do', 'does', 'did', 
            'will', 'would', 'could', 'should', 'may', 'might', 'must',
            'to', 'for', 'of', 'with', 'by', 'from', 'at', 'on', 'in',  
            'into', 'through', 'during', 'including',
            'and', 'or', 'but', 'so', 'for', 'nor', 
            'not', 'very', 'too', 'much', 'more', 'most',  
            'some', 'any', 'no', 'every', 'all', 'each', 'both', 'neither', 
            'one', 'two', 'first', 'second',  
            'then', 'now', 'when', 'where', 'why', 'how', 
        }

       
        if custom_stopwords:
            self.stopwords.update(custom_stopwords)

    def clean_text(self, text: str) -> str:

        if not text or not isinstance(text, str):
            return ""

        
        text = text.lower()


        text = re.sub(r"'", '', text)

      
        text = re.sub(r'[^a-z0-9\s]', ' ', text)

      
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def tokenize_and_remove_stopwords(self, text: str) -> List[str]:

        if not text or len(text) < 2:
            return []

       
        tokens = text.split()

        
        if self.use_stopwords:
            filtered_tokens = [
                word for word in tokens
                if word not in self.stopwords and len(word) > 1
            ]
        else:
            filtered_tokens = [word for word in tokens if len(word) > 1]

        return filtered_tokens

    def create_shingles(self, tokens: List[str]) -> Set[str]:

        if not tokens:
            return set()

       
        if len(tokens) < self.n_gram_size:
            return {" ".join(tokens)}

        
        shingles = set()
        for i in range(len(tokens) - self.n_gram_size + 1):
            shingle = " ".join(tokens[i:i + self.n_gram_size])
            shingles.add(shingle)

        return shingles

    def process_document(self, text: str) -> Set[str]:

        if not text:
            return set()

        cleaned = self.clean_text(text)
        tokens = self.tokenize_and_remove_stopwords(cleaned)
        return self.create_shingles(tokens)

    def process_corpus(self, documents: dict) -> dict:

        shingles_dict = {}

        for doc_id, text in documents.items():
            shingles_dict[doc_id] = self.process_document(text)

        return shingles_dict

    @staticmethod
    def jaccard_similarity(set1: Set, set2: Set) -> float:

        if not set1 or not set2:
            return 0.0

        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))

        if union == 0:
            return 0.0

        return intersection / union



if __name__ == "__main__":
   
    prep = Preprocessor(n_gram_size=3)

    doc = "What is the best way to learn Machine Learning and Data Mining in 2024?!!!"

    print("Original:", doc)
    print("=" * 50)


    shingles = prep.process_document(doc)

    print("Cleaned:", prep.clean_text(doc))
    print("Tokens:", prep.tokenize_and_remove_stopwords(prep.clean_text(doc)))
    print("Shingles:", shingles)
    print(f"Number of shingles: {len(shingles)}")