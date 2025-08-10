from data_ingetion import extract_and_load_data
from data_preprocessing import load_datasets, tokenize_and_get_sequence, prepare_input_sequence, get_train_test_split

if __name__ == "__main__":
    gutenberg_dataset_names = ['shakespeare-hamlet.txt']
    extract_and_load_data(gutenberg_dataset_names)

    data = load_datasets(gutenberg_dataset_names)
    tokenizer, sequence, total_words = tokenize_and_get_sequence(data)
    padded_sequence = prepare_input_sequence(sequence)

    X_train, X_test,y_train, y_test = get_train_test_split(padded_sequence, total_words)

