from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

m1= "good ok average"
m2= "bad notsogood ok"

a=TfidfVectorizer()
b=a.fit_transform([m1,m2])
c=cosine_similarity(b[0],b[1])
print(c)