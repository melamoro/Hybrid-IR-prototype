from rank_bm25 import BM25Okapi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from tqdm import tqdm
import nltk
import pickle
import os

'''
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')
'''
class BM25Indexer:
    def __init__(self, language='english'):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self.stop_words = set(nltk.corpus.stopwords.words(language))
        self.tokenizer = nltk.word_tokenize

    def preprocess(self, text):
        tokens = self.tokenizer(text.lower())
        return [t for t in tokens if t.isalnum() and t not in self.stop_words]

    def build_index(self, dataset):
        all_chunks = []

        for item in tqdm(dataset, desc="Indexing documents"):
            # Чанкинг контента
            chunks = self.text_splitter.split_text(item['content'])

            for chunk in chunks:
                processed = self.preprocess(chunk)
                all_chunks.append({
                    'tokens': processed,
                    'original': chunk,
                    'metadata': {
                    }
                })
        # Создаем BM25 индекс
        tokenized_corpus = [chunk['tokens'] for chunk in all_chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)
        self.documents = all_chunks

        return self

    def save_index(self, filename):
        with open(filename, 'wb') as f:
            pickle.dump({
                'index': self.bm25,
                'documents': self.documents
            }, f)

class BM25Search:
    def __init__(self, index_path="guides_bm25_index.pkl"):
        with open(index_path, 'rb') as f:
            #print(f)
            data = pickle.load(f)
            self.bm25 = data['index']
            self.documents = data['documents']

        self.tokenizer = nltk.word_tokenize
        self.stop_words = set(nltk.corpus.stopwords.words('english'))

    def search(self, query, limit=10):
        tokens = [t for t in self.tokenizer(query.lower())
                 if t.isalnum() and t not in self.stop_words]

        scores = self.bm25.get_scores(tokens)
        sorted_indices = sorted(range(len(scores)), key=lambda i: -scores[i])

        return [{
            'text': self.documents[i]['original'],
            'score': float(scores[i])
        } for i in sorted_indices[:limit]]
        
def delete_bm25_index(index_path: str):
    if os.path.isfile(index_path):
        os.remove(index_path)
        print(f"BM25 index '{index_path}' deleted ✅")
    else:
        print(f"BM25 index '{index_path}' does not exist ❌")