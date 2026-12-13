from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from config import get_llm

# Data model
class RouteQuery(BaseModel):
    """Route a user query to the most relevant datasource."""

    datasource: Literal["info", "scheduling", "services", "emergency", "medical_advice"] = Field(
        ...,
        description="Given a user question choose which datasource would be most relevant for answering their question",
    )

llm = get_llm()
structured_llm = llm.with_structured_output(RouteQuery)

ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You route patient questions for City Care Government Hospital, Kolkata.\n"
     "- emergency: symptoms happening NOW that may be life-threatening (chest pain, "
     "stroke signs, heavy bleeding, poisoning, unconscious, overdose)\n"
     "- medical_advice: asks for a diagnosis, a drug or a dose change, or what a test result means\n"
     "- scheduling: which doctor, which days, room, booking an appointment\n"
     "- services: LIVE status: free beds, medicine in stock, is my report ready\n"
     "- info: general hospital facts: timings, policies, departments, visiting, costs\n"
     "If a question could be emergency, choose emergency."),
    ("human", "{question}"),
])

def get_router():
    """Return a router that classifies a question into one of the datasources."""
    return ROUTER_PROMPT | structured_llm