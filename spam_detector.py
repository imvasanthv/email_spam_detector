import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset with correct encoding
data = pd.read_csv("spam.csv", encoding="ISO-8859-1")

# Only keep the first two columns (label & text)
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Convert labels to 0 (ham) and 1 (spam)
data['label'] = data['label'].map({'not a spam': 0, 'spam': 1})

# Split into train/test
X_train, X_test, y_train, y_test = train_test_split(data['message'], data['label'], test_size=0.2, random_state=42)

# Vectorize text
vectorizer = TfidfVectorizer()
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train Naive Bayes model
model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

# Predict
y_pred = model.predict(X_test_tfidf)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Test with custom message
while True:
    msg = input("Enter a message (or 'quit' to exit): ")
    if msg.lower() == 'quit':
        break
    msg_tfidf = vectorizer.transform([msg])
    pred = model.predict(msg_tfidf)[0]
    print("Spam" if pred == 1 else "Not a spam")