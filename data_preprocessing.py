import pickle
from typing import List

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split


def load_datasets(dataset_paths:List[str]) -> List[str]:

    data = []
    for dataset in dataset_paths:
        with open(dataset, 'r') as file:
            text = file.read().lower()
            data.append(text)

    return data

def tokenize_and_get_sequence(data:List[str]):
    vocab_size = 10000
    oov_token = "<UNK>"  # For words not in the vocabulary
    tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)

    tokenizer.fit_on_texts(data)
    print("Tokenizer initialized")
    word_index = tokenizer.word_index
    print(f"Found {len(word_index)} unique tokens.")

    sequence = tokenizer.texts_to_sequences(data)
    #Save the tokenizer
    with open('tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

    return tokenizer, sequence, len(word_index)+1

def prepare_input_sequence(sequences):
    input_sequences = []
    for line in sequences:
        for i in range(len(line)):
            n_gram_sequence = line[:i+1]
            input_sequences.append(n_gram_sequence)

    # Pad sequence
    max_sequence_len = max([len(x) for x in input_sequences])
    padded_sequences = pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre')
    return padded_sequences, max_sequence_len

def get_train_test_split(data, total_words):
    data = np.array(data)
    X, y = data[:, :-1], data[:, -1]
    # y = tf.keras.utils.to_categorical(y, num_classes=total_words)
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    return x_train, x_test, y_train, y_test


