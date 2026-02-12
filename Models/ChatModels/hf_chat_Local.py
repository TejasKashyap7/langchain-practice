from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

load_llm_localy = HuggingFacePipeline.from_model_id(

    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation"
)
model = ChatHuggingFace(llm=load_llm_localy)
result =model.invoke("Ram Ram Ji")
print(result)