from sentence_transformers import SentenceTransformer
import numpy as np
from collections import defaultdict
import pickle
import gzip

class VectorBase():
    
    def __init__(self, sentences:list = [], db:str = None):
        '''
        injests sentences, calculates the number of required buckets n, embeds sentences and assigns every vector to a bucket
        '''        

        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.random_vectors = None
        self.vectorbase = None

        if db:
            try:
                if db[-7:] != ".pkl.gz":
                    raise AttributeError("ERROR: vectorbase should be a .pkl.gz file")
                with gzip.open(db, 'rb') as f:
                    loaded_data = pickle.load(f)
                    # Handle both old format (just vectorbase) and new format (dict with both)
                    if isinstance(loaded_data, dict) and 'vectorbase' in loaded_data:
                        self.vectorbase = loaded_data['vectorbase']
                        self.random_vectors = loaded_data['random_vectors']
                    else:
                        # Old format - just vectorbase
                        self.vectorbase = loaded_data
                        # Cannot retrieve without random_vectors, but allow loading for viewing
                        print(f"WARNING: random_vectors not found in {db}. Retrieve function will not work.")
                    total_sentences = 0
                    for items in self.vectorbase.values():
                        total_sentences += len(items)
                    print(f"INFO: vectorbase loaded with {total_sentences}")
                    return
            except Exception as e:
                print(f"ERROR: could not load {db} vectorbase due to error: {e}")

        try:
            self.vectorbase = defaultdict(list) 

            n = int(np.log(len(sentences)) / np.log(2)) + 1

            # Generate n random vectors for the dimension 384 -> all-MiniLM-L6-v2
            self.random_vectors = np.random.normal(0, 1, size=(n, 384))

            sentence_vectors = self.model.encode(sentences)

            for sentence_vec, sentence in zip(sentence_vectors, sentences):
                sentence_bucket = ""
                for r in self.random_vectors:
                    bit = 0 if np.dot(sentence_vec, r) < 0 else 1
                    sentence_bucket += str(bit)
                self.vectorbase[sentence_bucket].append((sentence_vec, sentence))

            print(f"INFO: vectorbase created with {len(sentences)} sentences", end = "\n\n")

            return

        except Exception as e:

            print(f"ERROR: could not create vectorbase due to error: {e}")
        

    def __str__(self):
        '''
        prints how many vectors are there in the vectorstore and under which bucket
        '''
        result = []
        for signature in sorted(self.vectorbase.keys()):
            bucket_number = int(signature, 2)
            result.append(f"---- Bucket {bucket_number} ----\n")
            vector_bucket = self.vectorbase[signature]
            if len(vector_bucket) == 1:
                result.append(f"{vector_bucket[0][1]}: {str(vector_bucket[0][0][:4])[:-1]} ... ]")
            elif len(vector_bucket) == 2:
                for i in vector_bucket:
                    result.append(f"{i[1]}: {i[0][:4]} ...")
            else:
                result.append(f"{vector_bucket[0][1]}: {str(vector_bucket[0][0][:4])[:-1]} ... ]")
                result.append(f"{len(vector_bucket) - 2} more in the bucket")
                result.append(f"{vector_bucket[-1][1]}: {str(vector_bucket[-1][0][:4])[:-1]} ... ]")
            result.append(f"---- -------- ----\n")
        return "\n".join(result)

    def save(self, db:str):
        try:
            # Save both vectorbase and random_vectors so retrieve works after loading
            data_to_save = {
                'vectorbase': self.vectorbase,
                'random_vectors': self.random_vectors
            }
            with gzip.open(db + '.pkl.gz', 'wb') as f:
                pickle.dump(data_to_save, f)
            print(f"INFO: saved model as {db}.pkl.gz")
        except Exception as e:
            print(f"ERROR: could not save vectorbase as {db}.pkl.gz due to error: {e}")

    def retrieve(self, query:str, top_k = 10):
        try:
            if self.random_vectors is None:
                raise ValueError("ERROR: random_vectors not available. Cannot compute bucket hash. Please recreate the vectorbase or load a saved model that includes random_vectors.")
            
            target_embedding = self.model.encode([query])
            bucket = ""
            for r in self.random_vectors:
                bit = 0 if np.dot(r, target_embedding[0]) < 0 else 1
                bucket += str(bit)
            
            if bucket not in self.vectorbase:
                return []
            
            bucket_chunks = self.vectorbase[bucket]
            output = []
            for chunk in bucket_chunks:
                a = target_embedding[0]
                b = chunk[0]
                # Cosine similarity
                score = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
                formatted_chunk = {
                    "text": chunk[1],
                    "score": score
                }
                output.append(formatted_chunk)

            # Sort by score in descending order (highest scores first)
            output.sort(key=lambda x: x['score'], reverse=True)

            if len(output) > 0:
                return output[:top_k]
            else:
                return []

        except Exception as e:            
            print(f"ERROR: could not retrieve similar chunks due to error: {e}")
