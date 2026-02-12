from langchain_core.prompts import ChatPromptTemplate # this is new 
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from dotenv import load_dotenv

load_dotenv()
llm_info= HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)
model=ChatHuggingFace(llm = llm_info)

prompt = ChatPromptTemplate([ # don't forget that this is a list
    ("system","You are my Therapist I want help with {issue}"),
    ("human","I need to know how can I cover {topic} in {days}")
])

results = model.invoke(
    prompt.invoke({"issue":"Studies","topic":"langchain","days":"10"})
    
    )
print(results.content)