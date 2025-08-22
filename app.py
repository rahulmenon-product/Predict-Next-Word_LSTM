import streamlit as st
import numpy as np
import pickle
import tensorflow
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

#load the model
model = load_model('Next_word_lstm.h5')

#load the tokenizer
with open("tokenizer.pickle",'rb') as handle:
    tokenizer=  pickle.load(handle)

def predict_next_word(model,tokenizer,text,max_length):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_length:
        token_list = token_list[-(max_length-1):] #Ensure sequence length matches max_length-1
    token_list = pad_sequences(pad_sequences([token_list],maxlen=max_length,padding='pre'))
    predicted = model.predict(token_list,verbose=0)
    predicted_word_index = np.argmax(predicted, axis=1)
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

#Streamlit app

st.title("Next Word Prediction using LSTM")
input_text = st.text_input("Enter sequence of Words","To be or not to")

if st.button("Predict Next word"):
    max_sequence_len = model.input_shape[1] + 1  #retrieve lenght from model
    next_word = predict_next_word(model,tokenizer,input_text,max_sequence_len)
    st.write(f"The predicted next word is {next_word}")