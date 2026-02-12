from langchain_core.prompts import PromptTemplate # main line for prompts

from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

model_address = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation"
)

model = ChatHuggingFace(llm=model_address)
prompt=PromptTemplate(
    template="""
    You are a data analyst. Summarize this text in 3 bullet points: {text}
    There will be multiple variables in this example to 
    demonstrate PromptTemplate workings :

    Var1 : {variable1}
    Var2 : {variable2}
    Var3 : {variable3}
    Var4 : {variable4}
    """,
    input_variables=['text'],
    validate_template = True,
)

prompt.invoke("Dynamic Prompt")

