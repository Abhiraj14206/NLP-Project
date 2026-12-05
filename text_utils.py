"""Text preprocessing utilities shared by the notebook and Streamlit app."""
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for resource in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    try:
        nltk.download(resource, quiet=True)
    except Exception:
        pass

STOP_WORDS = set(stopwords.words("english")) - {"not", "no", "nor"}
_LEMMATIZER = WordNetLemmatizer()

def clean_text(text):
    """Lowercase, expand n't, remove non-letters, tokenize, filter and lemmatize."""
    if text is None:
        return ""
    text = str(text).lower()
    text = re.sub(r"\b([a-z]+)n't\b", r"\1 not", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [ _LEMMATIZER.lemmatize(token)
               for token in tokens
               if token not in STOP_WORDS and len(token) > 1 ]
    return " ".join(tokens)


class AveragedW2VClassifier:
    """Pickle-safe prediction wrapper for an averaged Word2Vec classifier."""
    def __init__(self, embedding_model, classifier):
        self.embedding_model = embedding_model
        self.classifier = classifier
        self.classes_ = classifier.classes_

    def _vectors(self, texts):
        import numpy as np
        vectors = []
        for text in texts:
            words = clean_text(text).split()
            known = [self.embedding_model.wv[w] for w in words
                     if w in self.embedding_model.wv]
            vectors.append(np.mean(known, axis=0) if known
                           else np.zeros(self.embedding_model.vector_size))
        return np.vstack(vectors)

    def predict_proba(self, texts):
        return self.classifier.predict_proba(self._vectors(texts))

    def predict(self, texts):
        return self.classifier.predict(self._vectors(texts))
