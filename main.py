from data_ingetion import extract_and_load_data
from data_preprocessing import load_datasets, tokenize_and_get_sequence, prepare_input_sequence, get_train_test_split
from network_trainer import train_lstm_model

if __name__ == "__main__":
    gutenberg_dataset_names = ['shakespeare-hamlet.txt']
    extract_and_load_data(gutenberg_dataset_names)

    data = load_datasets(gutenberg_dataset_names)
    tokenizer, sequence, total_words = tokenize_and_get_sequence(data)
    padded_sequence, max_sequence_len = prepare_input_sequence(sequence)

    X_train, X_test,y_train, y_test = get_train_test_split(padded_sequence, total_words)

    model, callbacks = train_lstm_model(max_sequence_len, total_words)

    history=model.fit(X_train,y_train,epochs=50,validation_data=(X_test,y_test),verbose=1,callbacks=callbacks)
    model.save("next_word_lstm.keras")
    print(model.summary())

