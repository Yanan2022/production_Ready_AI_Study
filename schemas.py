"""Pydantic models: the shapes our API accepts and promises to return."""

from pydantic import BaseModel, Field, model_validator


class QuizRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=500)
    num_questions: int = Field(default=3, ge=1, le=10)


class QuizQuestion(BaseModel):
    question: str = Field(min_length=1)
    options: list[str] = Field(min_length=4, max_length=4)
    answer: str
    explanation: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_options(self):
        if len(set(self.options)) != len(self.options):
            raise ValueError("options must all be different")
        if self.answer not in self.options:
            raise ValueError("answer must be exactly one of the options")
        return self


class Quiz(BaseModel):
    topic: str
    questions: list[QuizQuestion] = Field(min_length=1)


class NotesRequest(BaseModel):
    text: str = Field(min_length=1, max_length=100_000)


class NotesResponse(BaseModel):
    chunks_added: int
    total_chunks: int


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class AskResponse(BaseModel):
    answer: str
    sources: list[str]
