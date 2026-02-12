from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate(

    template="""
    You are a data analyst. Summarize this text in 3 bullet points: {text}
    There will be multiple variables in this example to 
    demonstrate PromptTemplate workings :

    Var1 : {variable1}
    Var2 : {variable2}
    Var3 : {v3}
    Var4 : {v4}
    """,
    input_variables=["text","variable1","variable2","v3","v4"],
    # Remember in input_variables you are telling that when 
    # PromptTemplate is invoked which variables we have to aspect
    # the names passed in this array will be same as names in prompt
    validate_template = True,

)

prompt.save("saved_prompt.json")