import requests
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import joblib


def create_embedding(text_list):
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text_list
        }
    )

    print("Status:", r.status_code)

    if r.status_code != 200:
        print("Ollama Error:")
        print(r.text)
        return None

    data = r.json()

    if "embeddings" not in data:
        print("Unexpected response:")
        print(data)
        return None

    return data["embeddings"]


jsons = os.listdir("jsons")

my_dicts = []
chunk_id = 0

BATCH_SIZE = 100

for json_file in jsons:

    with open(f"jsons/{json_file}", encoding="utf-8") as f:
        content = json.load(f)

    print(f"\nCreating Embeddings for {json_file}")

    chunks = content["chunks"]

    for start in range(0, len(chunks), BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        texts = [c["text"] for c in batch]

        print(
            f"Processing chunks {start + 1} - "
            f"{start + len(batch)}"
        )

        embeddings = create_embedding(texts)

        if embeddings is None:
            print(f"Failed for {json_file}")
            continue

        for chunk, embedding in zip(batch, embeddings):

            chunk["chunk_id"] = chunk_id
            chunk["embedding"] = embedding

            chunk_id += 1
            my_dicts.append(chunk)


# df = pd.DataFrame.from_records(my_dicts)

# print("\nFinal DataFrame:")
# print(df)


df = pd.DataFrame.from_records(my_dicts)
# print(df)
#save this dataframe
joblib.dump(df, "embeddings.joblib")
incoming_query = input("Ask a question: ")
question_embedding= create_embedding([incoming_query])
# print(question_embedding)
# a = create_embedding(["Cat sat on the mat", "sinjita dances on a mat"])
# print(a)


# find similarities of question_embedding with other embedding
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding']).shape)
similarities = cosine_similarity(
    np.vstack(df['embedding'].values),
    question_embedding
).flatten()
print(similarities)
top_results = 3
max_ind = similarities.argsort()[::-1][0:top_results]
print(max_ind)
new_df = df.loc[max_ind]
print(new_df[["title", "number", "text"]])