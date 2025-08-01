from django.shortcuts import render
from django.http import request, response
import nltk
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize,sent_tokenize
import nltk
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import warnings 
warnings.filterwarnings("ignore")



# we created stop_words instance
stop_words = set(stopwords.words("english"))


with open("pickles_files/ML_90.34%/LogisticR_model.pkl", "rb") as f:
    loaded_model = pickle.load(f)

with open("pickles_files\ML_90.34%/vectorizer.pkl", "rb") as f:
    loaded_vectorizer = pickle.load(f)



# we create text Preprocessing function
def text_preprocessing(n):
    text = n.lower()
    text = re.sub(r"[^a-z\s]", "", text)  # Keep only letters and spaces
    words = word_tokenize(text)
    return [word for word in words if word not in stop_words]


def models(name, text):
    if name=="ML":

        with open("pickles_files/ML_90.34%/LogisticR_model.pkl", "rb") as f:
            loaded_model = pickle.load(f)

        with open("pickles_files\ML_90.34%/vectorizer.pkl", "rb") as f:
            loaded_vectorizer = pickle.load(f)

        cleaned = text_preprocessing(text)
        vectorized = loaded_vectorizer.transform(cleaned)
        prediction = loaded_model.predict(vectorized)

        emotion_labels = ["Sadness", "Joy", "Love", "Anger", "Fear", "Surprise"]
        result = emotion_labels[int(prediction[0])]
        return result 
    
    elif name=="DL":
        # Load tokenizer
        with open('pickles_files/Deeplearning/keras_tokenizer.pkl', 'rb') as f:
            tokenizer = pickle.load(f)

        # Load trained model
        model = load_model("pickles_files/Deeplearning/tweet_model.h5")

        text=text.lower().strip()
        seq = tokenizer.texts_to_sequences([text])  # Wrap in list
        padded = pad_sequences(seq, maxlen=79, padding='post')  # Change maxlen as per training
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
        return emotion




def home(request):
    result = None
    if request.method == "POST":
        text = request.POST.get("text")
        model=request.POST.get("model")
        result = models(model, text)
    return render(request, "app/templates/index.html", {"result": result})
