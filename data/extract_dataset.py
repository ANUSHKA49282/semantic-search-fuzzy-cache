import tarfile
import os

DATA_PATH = "dataset/20_newsgroups.tar.gz"
EXTRACT_PATH = "dataset/20_newsgroups"

def extract_dataset():

    if not os.path.exists(EXTRACT_PATH):

        print("Extracting dataset...")

        with tarfile.open(DATA_PATH, "r:gz") as tar:
            tar.extractall("dataset")

        print("Done!")

    else:
        print("Dataset already extracted")


if __name__ == "__main__":
    extract_dataset()