import os

DATA_DIR = "dataset/20_newsgroups"

def load_documents():

    documents = []
    categories = []

    for category in os.listdir(DATA_DIR):

        category_path = os.path.join(DATA_DIR, category)

        if not os.path.isdir(category_path):
            continue

        for file in os.listdir(category_path):

            file_path = os.path.join(category_path, file)

            try:
                with open(file_path, "r", errors="ignore") as f:

                    text = f.read()

                    documents.append(text)
                    categories.append(category)

            except:
                continue

    return documents, categories


if __name__ == "__main__":

    docs, cats = load_documents()

    print("Total docs:", len(docs))
    print("Example category:", cats[0])