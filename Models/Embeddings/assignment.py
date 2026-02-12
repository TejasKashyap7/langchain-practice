from langchain_huggingface import HuggingFaceEmbeddings

from sklearn.metrics.pairwise import cosine_similarity
import os
os.environ[ 'HF_HOME'] = '/Users/tejas/Documents/LangChain'
embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

document=["Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]
doc_embed = embedding_model.embed_documents(document)

query="Jasprit Bumrah "
query_embed = embedding_model.embed_query(query)

# Finding Similarity between these 
score = cosine_similarity([query_embed],doc_embed)
# query_embed is passed in '[]' because cosine always wants vectors not a sigle one

index, sim = sorted(list(enumerate(score[0]) ),key=lambda x:x[1])[-1]

print(
    f'Most relevant to the query: "{query}" '
    f'is "{document[index]}"\n'
    f'With index {index} and similarity {sim}'
)
