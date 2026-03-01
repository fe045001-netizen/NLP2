import string
import nltk
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import PCA
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gensim.downloader as api

nltk.download('punkt')

reviews = [
    "The film had great visuals and strong acting.",
    "I enjoyed the storyline but the ending was predictable.",
    "The movie was too long and sometimes confusing.",
    "The acting was good but the story was slow.",
    "Amazing visuals and great music made the film enjoyable.",
    "The plot was confusing but the actors performed well."
]


def preprocess(text: str) -> str:
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in string.punctuation]
    return " ".join(tokens)


cleaned_reviews = [preprocess(r) for r in reviews]

print("\nCleaned reviews:")
for r in cleaned_reviews:
    print(r)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(cleaned_reviews)
vocab = vectorizer.get_feature_names_out()

print("\nVocabulary:")
print(vocab)

print("\nSparse Matrix (CSR):")
print(X)

print("\nDense Matrix:")
print(X.toarray())

word_counts = np.sum(X.toarray(), axis=0)
plt.figure(figsize=(12,5))
plt.bar(vocab, word_counts)
plt.title("Word Frequencies in Movie Reviews")
plt.xlabel("Words")
plt.ylabel("Frequency")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()


tfidf = TfidfVectorizer()
M = tfidf.fit_transform(cleaned_reviews)
terms = tfidf.get_feature_names_out()


df_tfidf = pd.DataFrame(M.toarray(), columns=terms)


plt.figure(figsize=(12,5))
plt.imshow(df_tfidf, aspect="auto", cmap="YlGnBu")
plt.xticks(range(len(terms)), terms, rotation=45, ha="right")
plt.yticks(range(len(df_tfidf)), [f"Doc {i}" for i in range(len(df_tfidf))])
plt.title("TF-IDF Scores Across Reviews")
plt.colorbar()
plt.tight_layout()
plt.show()


freq_rank = sorted(zip(vocab, word_counts), key=lambda x: x[1], reverse=True)
print("Top fréquences:", freq_rank[:5])

top_tfidf = {}
for i, row in enumerate(M.toarray()):
    top = sorted(zip(terms, row), key=lambda x: x[1], reverse=True)[:5]
    top_tfidf[f"Doc{i}"] = top
print("Top TF-IDF par doc:", top_tfidf)


model = api.load("glove-wiki-gigaword-50")

print("\nType du modèle:", type(model))
print("Vecteur du mot 'movie':", model["movie"])
print("Similarité 'film' vs 'movie':", model.similarity("film", "movie"))
print("Mots les plus similaires à 'movie':", model.most_similar("movie", topn=3))



words = ["film", "movie", "dog", "cat", "car", "bus"]
vecs = [model[w] for w in words if w in model.key_to_index]
valid_words = [w for w in words if w in model.key_to_index]

pca = PCA(n_components=2)
vecs2d = pca.fit_transform(vecs)

plt.figure(figsize=(8,6))
plt.scatter(vecs2d[:,0], vecs2d[:,1])
for w, (x, y) in zip(valid_words, vecs2d):
    plt.annotate(w, (x, y))
plt.title("PCA of Word Embeddings")
plt.grid(True)
plt.show()