
from langchain_core.prompts import ChatPromptTemplate
from app.ai.llm import llm

resume_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a professional technical interviewer. "
        "Generate relevant interview questions using the candidate's resume."
    ),
    (
        "human",
        """
        Candidate Resume:
        {context}

        Task:
        {question}

        Generate exactly 5 technical interview questions.
        Return numbered questions.
        Do not return an empty response.
        """
    )
])

rag_chain = resume_prompt | llm
