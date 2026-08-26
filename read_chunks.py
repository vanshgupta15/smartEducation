# import requests
# import os
# import json
# import numpy as np
# import pandas as pd
# from sklearn.metrics.pairwise import cosine_similarity
# import joblib

# def create_embedding(text_list):
#     r = requests.post(
#         "http://localhost:11434/api/embed",
#         json={
#             "model": "bge-m3",
#             "input": text_list
#         }
#     )

#     print(r.status_code)
#     # print(r.text)

#     embedding = r.json()["embeddings"]
#     return embedding


# jsons = os.listdir("jsons")  # List all the jsons 
# my_dicts = []
# chunk_id = 0

# for json_file in jsons:
#     with open(f"jsons/{json_file}") as f:
#         content = json.load(f)
#     print(f"Creating Embeddings for {json_file}")
#     embeddings = create_embedding([c['text'] for c in content['chunks']])
       
#     for i, chunk in enumerate(content['chunks']):
#         chunk['chunk_id'] = chunk_id
#         chunk['embedding'] = embeddings[i]
#         chunk_id += 1
#         my_dicts.append(chunk)
# #     break    
# # print(my_dicts)

# df = pd.DataFrame.from_records(my_dicts)
# # print(df)
# #save this dataframe
# joblib.dump(df, "embeddings.joblib")
# incoming_query = input("Ask a question: ")
# question_embedding= create_embedding([incoming_query])
# # print(question_embedding)
# # a = create_embedding(["Cat sat on the mat", "sinjita dances on a mat"])
# # print(a)


# # find similarities of question_embedding with other embedding
# # print(np.vstack(df['embedding'].values))
# # print(np.vstack(df['embedding']).shape)
# similarities = cosine_similarity(
#     np.vstack(df['embedding'].values),
#     question_embedding
# ).flatten()
# print(similarities)
# top_results = 3
# max_ind = similarities.argsort()[::-1][0:top_results]
# print(max_ind)
# new_df = df.loc[max_ind]
# print(new_df[["title", "number", "text"]])