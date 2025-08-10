from typing import List

import nltk

nltk.download('gutenberg')
# Import data
from nltk.corpus import gutenberg


def extract_and_load_data(gutenberg_dataset_name: List[str]):
    for name in gutenberg_dataset_name:
        # Extract data
        data = gutenberg.raw(name)

        # Save data in project
        with open(name, 'w') as file:
            file.write(data)
    print("Data ingestion completed")
