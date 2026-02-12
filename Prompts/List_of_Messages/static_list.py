from langchain_core.messages import SystemMessage,HumanMessage,AIMessage
from langchain_huggingface import HuggingFaceEndpoint,ChatHuggingFace
from dotenv import load_dotenv

load_dotenv()
llm_info = HuggingFaceEndpoint(
    repo_id="meta-llama/Llama-3.1-8B-Instruct",
    task="text-generation"
)
model= ChatHuggingFace(llm=llm_info)

# For demonstration we are creating a chat bot using while loop 

list_of_messages=[SystemMessage(content="You are my therapist help me to focus in studies "),]
while True:
    usr_message = input("User : ")
    if usr_message=="exit":
        break
    list_of_messages.append(HumanMessage(content=usr_message))
    result = model.invoke(usr_message)
    print(result.content)
    list_of_messages.append(AIMessage(content=result.content))# Always remember to pass result.content
print(list_of_messages)
