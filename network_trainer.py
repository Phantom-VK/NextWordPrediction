import numpy as np
from keras.src.utils import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping


# In train_lstm_model function
def train_lstm_model(max_sequence_len, total_words):
    early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    model = Sequential()


    model.add(Embedding(total_words, 100, input_length=max_sequence_len - 1))

    model.add(LSTM(150, return_sequences=True))
    model.add(Dropout(0.2))
    model.add(LSTM(100))
    model.add(Dense(total_words, activation='softmax'))

    model.compile(loss="sparse_categorical_crossentropy", optimizer='adam', metrics=['accuracy'])

    return model, [early_stopping]


def predict_next_word(model, tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len - 1):]

    token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding='pre')

    predicted_probs = model.predict(token_list, verbose=0)

    predicted_word_index = np.argmax(predicted_probs, axis=1)

    # Instead of looping, we create a reverse mapping.
    reverse_word_index = {index: word for word, index in tokenizer.word_index.items()}

    # Find the word using the index directly. Use .get() for safety.
    predicted_word = reverse_word_index.get(predicted_word_index, None)

    return predicted_word
