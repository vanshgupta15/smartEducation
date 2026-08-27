import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests

def create_embedding(text_list):
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text_list
        }
    )

    print(r.status_code)
    # print(r.text)

    embedding = r.json()["embeddings"]
    return embedding


df = joblib.load('embeddings.joblib')

def inference(prompt):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3.2",
            "prompt": prompt,
            "stream": False
        }
    )

    response = r.json()
    print(response)

    return response
    
    
    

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
# print(similarities)
top_results = 5
max_ind = similarities.argsort()[::-1][0:top_results]
# print(max_ind)
new_df = df.loc[max_ind]
# print(new_df[["title", "number", "text"]])

prompt = f'''I am teaching Software Engineering Here are video subtitle  chunks containing video title, video number,start time in second, end time in seconds, the text at that: 

{new_df[["title", "number","text", "start", "end"]].to_json(orient = "records")}
----------------------------------------------

{incoming_query}
User asked this question related to the video chunks, you have to answer in a human way(dont mention the above format, its just for you) where and how much content is taught where video(in which video and at waht timestamp) and guide the user to go to that particular video. If user asked the unrealated question, tell him that you can only answer questions related to the course

'''


with open("prompt.txt", "w") as f:
    f.write(prompt)
response = inference(prompt)["response"]
print(response)

with open("response.txt", "w") as f:
    f.write(response)

# for index, item in new_df.iterrows():
#     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])