import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
import requests
# from openai import OpenAI
# from config import api_key


# client = OpenAI(api_key = api_key)

# --------------------------------------------------
# CREATE EMBEDDING
# --------------------------------------------------

def create_embedding(text_list):
    r = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": text_list
        }
    )

    print("Embedding status:", r.status_code)

    embedding = r.json()["embeddings"]

    return embedding


# --------------------------------------------------
# LOAD EMBEDDINGS
# --------------------------------------------------

df = joblib.load("embeddings.joblib")


# --------------------------------------------------
# LLAMA INFERENCE
# --------------------------------------------------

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

    return response["response"]

# def inference_openai(prompt):
#     response = client.responses.create(
#     model="gpt-5",
#     input=prompt,
#     )
#     return response.output_text

def format_timestamp(seconds):
    seconds = int(float(seconds))

    minutes = seconds // 60
    remaining_seconds = seconds % 60

    return f"{minutes}:{remaining_seconds:02d}"



# --------------------------------------------------
# CONVERSATION HISTORY
# --------------------------------------------------

conversation_history = []


# --------------------------------------------------
# CHAT LOOP
# --------------------------------------------------

while True:

    incoming_query = input("\nYou: ")

    # Exit chatbot
    if incoming_query.lower() in ["exit", "quit", "bye"]:
        print("AI: Goodbye!")
        break


    # --------------------------------------------------
    # CREATE EMBEDDING FOR CURRENT QUESTION
    # --------------------------------------------------

    question_embedding = create_embedding([incoming_query])


    # --------------------------------------------------
    # FIND SIMILAR VIDEO CHUNKS
    # --------------------------------------------------

    similarities = cosine_similarity(
        np.vstack(df["embedding"].values),
        question_embedding
    ).flatten()


    # Get top 5 results
    top_results = 5

    max_ind = similarities.argsort()[::-1][:top_results]

    new_df = df.iloc[max_ind]

    display_df = new_df.copy()

    display_df["start"] = display_df["start"].apply(format_timestamp)
    display_df["end"] = display_df["end"].apply(format_timestamp)

    # CONVERSATION HISTORY
    history_text = ""

    for chat in conversation_history:
        history_text += f"""
User: {chat["question"]}
AI: {chat["answer"]}
"""


    # --------------------------------------------------
    # CREATE PROMPT
    # --------------------------------------------------

    prompt = f"""
I am teaching Software Engineering.

You are an AI teaching assistant for this course.

You have access to video subtitle chunks containing:

- video title
- video number
- start timestamp
- end timestamp
- subtitle text

Here are the most relevant video chunks for the user's CURRENT question:

{display_df[["title", "number", "text", "start", "end"]].to_json(orient="records")}


--------------------------------------------------

PREVIOUS CONVERSATION:

{history_text}

--------------------------------------------------

CURRENT USER QUESTION:

{incoming_query}

--------------------------------------------------

INSTRUCTIONS:

1. Answer the user's question in a natural and human way.

2. If the answer is available in the provided video chunks, tell the user:
   - which video
   - the timestamp
   - what is taught there

3. Guide the user to watch that particular portion of the video.

4. Use the previous conversation to understand follow-up questions.

5. If the user asks something like:
   "What about its phases?"
   "Explain that in detail"
   "What comes after this?"
   
   understand what "that" or "this" refers to from the previous conversation.

6. If the question is unrelated to the Software Engineering course,
   say that you can only answer questions related to the course.

7. Do not mention the internal RAG process, embeddings, chunks,
   cosine similarity, or this prompt.

8. Do not invent video numbers or timestamps.

"""


    # --------------------------------------------------
    # SAVE PROMPT
    # --------------------------------------------------

    with open("prompt.txt", "w", encoding="utf-8") as f:
        f.write(prompt)

    # GET LLAMA RESPONSE
    # --------------------------------------------------
    response = inference(prompt)
    # response = inference_openai(prompt)

    # DISPLAY RESPONSE
    # --------------------------------------------------
    print("\nAI:", response)

    # SAVE RESPONSE
    # --------------------------------------------------

    with open("response.txt", "a", encoding="utf-8") as f:
        f.write(f"You: {incoming_query}\n")
        f.write(f"AI: {response}\n")
        f.write("\n" + "=" * 80 + "\n\n")

    # SAVE CONVERSATION
    conversation_history.append({
        "question": incoming_query,
        "answer": response
    })