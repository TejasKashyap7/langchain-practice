from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint 
# HuggingFaceEndpoint is for api calling from HuggingFace
from dotenv import load_dotenv # This will load all api key's in OS env
import os 


load_dotenv()

llm= HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",# Mention which model which we want to use
    task="text-generation", # Task we want this model to perform
)

model = ChatHuggingFace(llm=llm)

result =model.invoke("How You doing ? ")
print(result.content)
