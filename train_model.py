import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# 1. Load the Cleaned Data
print("--- Loading Cleaned Data ---")
try:
    df = pd.read_csv('cleaned_resume.csv')
    print(f"Loaded {len(df)} resumes.")
except:
    print("Error: 'cleaned_resume.csv' not found. Did you run Step 2?")
    exit()

# 2. Convert Categories to Numbers (e.g., "Data Science" -> 0, "HR" -> 1)
print("Encoding categories...")
var_mod = ['Category']
le = LabelEncoder()
df['Category_ID'] = le.fit_transform(df['Category'])

# 3. Convert Text to Numbers (Vectorization)
# This turns words into a giant grid of numbers
print("Vectorizing text (this might take a second)...")
requiredText = df['Cleaned_Resume'].values
word_vectorizer = TfidfVectorizer(
    sublinear_tf=True,
    stop_words='english',
    max_features=1500
)
word_vectorizer.fit(requiredText)
WordFeatures = word_vectorizer.transform(requiredText)

# 4. Split Data: 80% for Training, 20% for Testing
print("Splitting data for training...")
X_train, X_test, y_train, y_test = train_test_split(
    WordFeatures, 
    df['Category_ID'], 
    random_state=0, 
    test_size=0.2
)

# 5. Train the Model (K-Nearest Neighbors)
print("Training the model...")
clf = KNeighborsClassifier()
clf.fit(X_train, y_train)

# 6. Check Accuracy
prediction = clf.predict(X_test)
print(f"\nModel Accuracy: {clf.score(X_test, y_test):.2%}")

# 7. Save the Files (We need these for the Website!)
print("Saving the model and vectorizer...")
pickle.dump(clf, open('clf.pkl', 'wb'))
pickle.dump(word_vectorizer, open('tfidf.pkl', 'wb'))
pickle.dump(le, open('encoder.pkl', 'wb'))

print("\n--- Success! ---")
print("Created 'clf.pkl' (The Brain)")
print("Created 'tfidf.pkl' (The Translator)")
print("Created 'encoder.pkl' (The Decoder)")