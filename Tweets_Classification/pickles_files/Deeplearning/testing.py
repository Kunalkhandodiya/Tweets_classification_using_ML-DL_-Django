from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np
import warnings 
warnings.filterwarnings("ignore")

# Load tokenizer
with open('keras_tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

# Load trained model
model = load_model("tweet_model.h5")

# Define your own preprocessing function
def text_preprocessing(text):
    text = text.lower().strip()
    # Add more preprocessing steps if needed
    return text

# Input text
input_text = "you are angery man"
text = text_preprocessing(input_text)

# Tokenize and pad
seq = tokenizer.texts_to_sequences([text])  # Wrap in list
padded = pad_sequences(seq, maxlen=79, padding='post')  # Change maxlen as per training


# Emotion label mapping
emotion_labels = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}

# Predict
pred = model.predict(padded)

# Get predicted class
pred_class = pred.argmax()
emotion = emotion_labels[pred_class]

print("Predicted emotion:", emotion)
