from langchain_huggingface import HuggingFaceEmbeddings
# There is only a download model version no EndPoint API version

import os

os.environ[ 'HF_HOME'] = '/Users/tejas/Documents/LangChain'
embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

'''
From this point you can have 2 types of query

1. Query   --> Use name_of_model_you_created.embed_query()      --> Single string input 
2. Document --> Use name_of_model_you_created.embed_documents() --> Multiple string input

'''

# 1 query 

query= "Hey I am Tejas"
vector = embedding_model.embed_query(query)
#print(vector)



# 2. Document 
document = [
"Ram Ram Ji",
"I am Tejas",
"I am new to GenAI",
"I aspire to do big stuff here",
"I will go git push of all this code",
]
vectors= embedding_model.embed_documents(document)

print("Here are all the vectors mfs : \n"+vectors)