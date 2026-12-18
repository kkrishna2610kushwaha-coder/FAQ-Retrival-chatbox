
# ==========================================
# PROBLEM 3: FAQ RETRIEVAL CHATBOT
# ==========================================

# 1. IMPORT LIBRARIES
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 2. PREPARE FAQ DATASET
# ==========================================

faq_data = {
    "Question": [
        "What is artificial intelligence?",
        "What is machine learning?",
        "How do computers learn from examples?",
        "What is deep learning?",
        "What is natural language processing?",
        "What is Python programming?",
        "What is a programming language?",
        "What is a database?",
        "What is cloud computing?",
        "What is data science?",
        "What is a neural network?",
        "What is supervised learning?",
        "What is unsupervised learning?",
        "What is a chatbot?",
        "What is computer vision?",
        "What is an algorithm?",
        "What is big data?",
        "What is cybersecurity?",
        "What is the internet?",
        "What is a search engine?"
    ],

    "Answer": [
        "Artificial Intelligence is a technology that enables machines to perform tasks that normally require human intelligence.",
        "Machine Learning is a branch of AI that allows computers to learn patterns from data and make predictions.",
        "Computers learn from examples using machine learning algorithms that identify patterns in training data.",
        "Deep Learning is a subset of machine learning that uses multi-layered neural networks.",
        "Natural Language Processing enables computers to understand and process human language.",
        "Python is a high-level programming language known for its simple syntax and versatility.",
        "A programming language is used to provide instructions that computers can execute.",
        "A database is an organized collection of information that can be stored and accessed electronically.",
        "Cloud computing provides computing resources such as storage and servers over the internet.",
        "Data Science combines statistics, programming, and domain knowledge to extract useful insights from data.",
        "A neural network is a computing model inspired by the structure of the human brain.",
        "Supervised learning trains a model using labelled data containing inputs and correct outputs.",
        "Unsupervised learning identifies hidden patterns in data without predefined labels.",
        "A chatbot is a software application that communicates with users through text or voice.",
        "Computer vision enables computers to interpret and understand images and videos.",
        "An algorithm is a sequence of instructions used to solve a particular problem.",
        "Big Data refers to extremely large and complex datasets that require specialized processing.",
        "Cybersecurity protects computers, networks, and information from digital threats.",
        "The internet is a global network connecting computers and devices.",
        "A search engine helps users find information on the internet."
    ]
}

df = pd.DataFrame(faq_data)

print("FAQ Dataset:")
print(df)

print("\nTotal FAQs:", len(df))

# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-z\s]', '', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


df["Clean_Question"] = df["Question"].apply(clean_text)

# ==========================================
# 4. TF-IDF VECTORIZATION
# ==========================================

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english"
)

faq_vectors = vectorizer.fit_transform(
    df["Clean_Question"]
)

print("\nTF-IDF Matrix Shape:")
print(faq_vectors.shape)

# ==========================================
# 5. FAQ CHATBOT FUNCTION
# ==========================================

THRESHOLD = 0.25

def faq_chatbot(user_question):

    cleaned_question = clean_text(user_question)

    # Convert user question using the same vectorizer
    user_vector = vectorizer.transform(
        [cleaned_question]
    )

    # Calculate cosine similarity
    similarity_scores = cosine_similarity(
        user_vector,
        faq_vectors
    ).flatten()

    # Find the most similar FAQ
    best_match_index = similarity_scores.argmax()

    best_score = similarity_scores[best_match_index]

    print("\nUser Question:")
    print(user_question)

    # Check similarity threshold
    if best_score >= THRESHOLD:

        print("\nMatched FAQ:")
        print(df.iloc[best_match_index]["Question"])

        print("\nChatbot Answer:")
        print(df.iloc[best_match_index]["Answer"])

        print("\nSimilarity Score:",
              round(best_score, 4))

    else:

        print("\nChatbot Answer:")
        print(
            "Sorry, I could not find a suitable answer. "
            "Please try asking another question."
        )

        print("\nBest Similarity Score:",
              round(best_score, 4))

# ==========================================
# 6. TEST CHATBOT
# ==========================================

faq_chatbot(
    "How do computers learn from examples?"
)

# Additional test questions

faq_chatbot(
    "Explain artificial intelligence"
)

faq_chatbot(
    "Can you tell me about Python?"
)

faq_chatbot(
    "What is deep learning?"
)

faq_chatbot(
    "Who won the football match yesterday?"
)

# ==========================================
# 7. RANK TOP 5 MATCHING FAQs
# ==========================================

def rank_faqs(user_question):

    cleaned = clean_text(user_question)

    user_vector = vectorizer.transform([cleaned])

    scores = cosine_similarity(
        user_vector,
        faq_vectors
    ).flatten()

    top_indices = scores.argsort()[::-1][:5]

    ranking = pd.DataFrame({
        "FAQ Question": df.iloc[top_indices]["Question"].values,
        "Answer": df.iloc[top_indices]["Answer"].values,
        "Similarity": scores[top_indices]
    })

    print("\nTOP 5 MATCHING FAQs")

    print(ranking.to_string(index=False))

    return ranking


rank_faqs("How can machines learn using data?")

# ==========================================
# 8. VISUALIZE SIMILARITY SCORES
# ==========================================

def plot_similarity(user_question):

    cleaned = clean_text(user_question)

    user_vector = vectorizer.transform([cleaned])

    scores = cosine_similarity(
        user_vector,
        faq_vectors
    ).flatten()

    top_indices = scores.argsort()[::-1][:5]

    plot_data = pd.DataFrame({
        "Question": df.iloc[top_indices]["Question"].values,
        "Similarity": scores[top_indices]
    })

    plt.figure(figsize=(10, 5))

    sns.barplot(
        data=plot_data,
        x="Similarity",
        y="Question",
        hue="Question",
        palette="viridis",
        legend=False
    )

    plt.title("Top 5 FAQ Similarity Scores")

    plt.xlabel("Cosine Similarity")

    plt.ylabel("FAQ Questions")

    plt.tight_layout()

    plt.show()


plot_similarity(
    "How do computers learn from examples?"
)

# ==========================================
# 9. INTERACTIVE CHATBOT
# ==========================================

print("\n================================")
print("WELCOME TO FAQ CHATBOT")
print("Type 'exit' to stop the chatbot")
print("================================")

while True:

    user_input = input("\nYou: ")

    if user_input.lower().strip() == "exit":
        print("Chatbot: Thank you! Goodbye.")
        break

    faq_chatbot(user_input)
