from typing import TypedDict,Annotated,Optional,Literal

class Study(TypedDict):
    duration:int
    subject:Annotated[str,"Summary of what is Subject"]
    teacher:Annotated[Optional[str],"Name of teacher"]
    difficulty : Annotated[Optional[Literal["Easy","Medium","Hard"]],"Difficulty level"]
    

content : Study = {"subject":"LangChain","duration":3}


# For models that supports built in sturcture output 
# assume model is an openAI model
structured_model = model.with_structured_output(Study)
result = structured_model.invoke("I want to study LangChain for 3 days")

print(result["subject"])
print(result["duration"])