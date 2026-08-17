import re
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import pickle
import numpy as np

# Safe loader that only connects to internet if files are missing
def ensure_nltk_resources():
    resources = {
        'tokenizers/punkt': 'punkt',
        'tokenizers/punkt_tab': 'punkt_tab',
        'corpora/stopwords': 'stopwords',
        'corpora/wordnet': 'wordnet'
    }
    for path, name in resources.items():
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(name, quiet=True)
            except Exception:
                pass

ensure_nltk_resources()

def preprocess_text(text):
    text = re.sub(r"http\S+", "", text)  # Remove URLs
    text = re.sub(r"@\w+", "", text)  # Remove usernames
    text = re.sub(r"[^a-zA-Z0-9\s]+", "", text)  # Remove emojis
    text = re.sub(r"[^\w\s]", "", text)  # Remove remaining special characters
    text = " ".join(text.split())  # Remove extra whitespace

    text = text.lower()  # Lowercase the text

    words = nltk.word_tokenize(text) # Tokenize words in the texts
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    words = [word for word in words if not word in stop_words] 
    # Lemmatize words to their root form
    lemmatizer = WordNetLemmatizer()
    lemmatized_words = [lemmatizer.lemmatize(word) for word in words] 

    return " ".join(lemmatized_words)

def create_document_embedding(data_cell, embedding_model):
    embeddings = []
    for document in data_cell:
        document_words = document.split()
        valid_words = [word for word in document_words if word in embedding_model.key_to_index]
        if valid_words:
            word_indices = [embedding_model.key_to_index[word] for word in valid_words]
            word_representations = embedding_model.vectors[word_indices]
            embeddings.append(np.mean(word_representations, axis=0))
        else:
            print(document)
    return embeddings

def process_user_input(user_text, domain_name, embedding_models, classifiers):
    # Preprocess the user input
    preprocessed_text = preprocess_text(user_text)

    # Initialize the results dictionary
    results = {}

    for embedding_name, embedding_model in embedding_models:
        # Create a document embedding for the preprocessed user input
        document_embedding = create_document_embedding([preprocessed_text], embedding_model)

        # Predict using each classifier in the domain
        for clf_name, clf in classifiers:
            # Load the saved model
            model_filename = f"classifier_model/{domain_name}/{domain_name}_{embedding_name}_{clf_name}_model.sav"
            with open(model_filename, 'rb') as f:
                loaded_model = pickle.load(f)

            # Predict the label for the user input
            prediction = loaded_model.predict(document_embedding)

            # Store the prediction result using clf_name as the key
            if clf_name not in results:
                results[clf_name] = {}
            results[clf_name][embedding_name] = prediction[0]

    print(results)
    return results
