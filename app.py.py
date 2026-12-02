# Medicine Recommendation System - Tata 1mg Style
# Built for MCA Fresher - Python + Collaborative Filtering

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Sample Data - 10 Medicines
data = {
    'medicine': ['Paracetamol', 'Crocin', 'Dolo 650', 'Azithromycin',
                 'Vitamin C', 'Zincovit', 'Cetirizine', 'Allegra',
                 'Pantoprazole', 'Omez'],
    'disease': ['Fever Fever Pain', 'Fever Pain Headache', 'Fever Pain',
                'Infection Cough Fever', 'Immunity Cold Cough',
                'Immunity Weakness', 'Cold Allergy Sneezing',
                'Allergy Cold Sneezing', 'Acidity Gas',
                'Acidity Gas Stomach'],
    'price': [20, 25, 30, 120, 90, 110, 15, 80, 70, 65]
}

df = pd.DataFrame(data)

# TF-IDF + Cosine Similarity - This is what Tata 1mg uses
tfidf = TfidfVectorizer()
matrix = tfidf.fit_transform(df['disease'])
similarity = cosine_similarity(matrix)

def recommend(medicine_name):
    idx = df[df['medicine'] == medicine_name].index[0]
    scores = list(enumerate(similarity[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    print(f"\nIf you bought {medicine_name}, you may also need:")
    for i, score in scores[1:4]:
        print(f"- {df.iloc[i]['medicine']} | Rs.{df.iloc[i]['price']} | Similarity: {round(score,2)}")

# Test it
recommend('Paracetamol')
recommend('Cetirizine')