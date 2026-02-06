from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

stdskills= "python java R"
internshipskills = "python with AI  AIskills"
a=TfidfVectorizer()
b=a.fit_transform([stdskills,internshipskills])
c=cosine_similarity(b[0],b[1])
print(c)