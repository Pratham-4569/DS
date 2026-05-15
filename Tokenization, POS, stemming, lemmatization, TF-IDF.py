# Import required libraries
import nltk
import pandas as pd

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from sklearn.feature_extraction.text import TfidfVectorizer


nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger_eng')


text = """Tokenization is the first step in text analytics.
The process of breaking down text into words is called tokenization."""


print("Sentence Tokenization:")
print(sent_tokenize(text))


print("\nWord Tokenization:")
words = word_tokenize(text)
print(words)
 
stop_words = set(stopwords.words("english"))

filtered = []

for w in words:
    if w.lower() not in stop_words:
        filtered.append(w)

print("\nAfter Stop Words Removal:")
print(filtered)


ps = PorterStemmer()

print("\nStemming:")

for w in filtered:
    print(w, "->", ps.stem(w))


lm = WordNetLemmatizer()

print("\nLemmatization:")

for w in filtered:
    print(w, "->", lm.lemmatize(w))


print("\nPOS Tagging:")
print(nltk.pos_tag(words))


doc1 = "Jupiter is the largest planet"
doc2 = "Mars is the fourth planet from the sun"

documents = [doc1, doc2]

vectorizer = TfidfVectorizer()

result = vectorizer.fit_transform(documents)

df = pd.DataFrame(
    result.toarray(),
    columns=vectorizer.get_feature_names_out()
)

print("\nTF-IDF Matrix:")
print(df)