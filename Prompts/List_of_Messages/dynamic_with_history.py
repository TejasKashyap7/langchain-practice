from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder #New
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()
llm_endpoint = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)
model = ChatHuggingFace(llm=llm_endpoint)

prompt=ChatPromptTemplate([
    ("system","You are my Therapist I want help with {issue}"),
    MessagesPlaceholder(variable_name="varibale_history"),
    ("human","I need to know how can I cover {topic} in {days}")
])

# loading History
list_with_history = [] # we will be storing chat history here
with open ('/Users/tejas/Documents/LangChain/Prompts/List_of_Messages/chat_history.txt') as f:
    list_with_history.extend(f.readlines())

# Creating Prompt
final_prompt=prompt.invoke({
    "varibale_history":list_with_history,
    "issue":"Studies",
    "topic":"LangChain",
    "days":3,
})
result=model.invoke(final_prompt)
print(result)
