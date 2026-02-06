from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sentences=["i enjoy studying AI",
           "i like AI"]

a=TfidfVectorizer()

b=a.fit_transform(sentences)

c=cosine_similarity(b[0],b[1])
print(c)