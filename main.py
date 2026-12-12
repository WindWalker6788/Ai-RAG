import json
import logging

from fastapi import FastAPI, Body, Header, HTTPException
from openai import OpenAI
from sqlalchemy.orm import Mapped,  mapped_column
from sqlalchemy import select
from database import Base, engine, SessionLocal
from pgvector.sqlalchemy import Vector
from pydantic import BaseModel
logging.basicConfig(level=logging.INFO)


class Retriver(Base):
    __tablename__ = "storage"

    id: Mapped[int] = mapped_column(primary_key=True)

    data: Mapped[str]

    title: Mapped[str]

    source: Mapped[str]

    embedding: Mapped[list[float]] = mapped_column(Vector(768))

Base.metadata.create_all(engine)

app = FastAPI()

client = OpenAI(
    base_url="http://localhost:11434/v1/",
    api_key="Gemma",)


class Document(BaseModel):
    data: str

    title: str

    source: str


def get_embedding(text: str) -> list[float]:

    result = client.embeddings.create(model="nomic-embed-text", input=text)

    return result.data[0].embedding


@app.post("/save-document")

def save_document(request: Document):

    vector = get_embedding(request.data)

    save = Retriver(data=request.data, title=request.title, source=request.source, embedding=vector)

    with SessionLocal() as db:
        db.add(save)
        db.commit()
        logging.info("Документ сохранен")

    return {"message": "Документ успешно сохранён"}



def load_message(vector: list[float]) -> list[Retriver]:

    with SessionLocal() as db:
       result = db.scalars(select(Retriver).order_by(Retriver.embedding.cosine_distance(vector)).limit(1)).all()

    return result


@app.post("/information")

def getinformation(request: str = Body(..., media_type="text/plain"),
    temperature: float=Header(
    default=0.5,
    ge=0,
    le=1,
    alias="temperature",
)):
    vector = get_embedding(request)

    logging.info("Создан вектор")

    load = load_message(vector)

    logging.info("Сообщение в базей найдено")

    if not load:
        raise HTTPException(
            status_code=404,
            detail="Подходящий документ не найден"
        )
    else:
        logging.info("Документ найден")

    try:
        result = client.chat.completions.create(
            model="gemma3:4b",
            messages=[
                {
                    "role": "system",
                    "content": "Ты эксперт по кошкам и собакам, который разбирается в породах, дресировке"
                               "Отвечай только на русском языке. "
                               "Не придумывай факты и даты. "
                               "Пиши обычным текстом без Markdown. "
                               "Не используй символы #, *, списки и заголовки. "
                               "Не делай переносы строк. "

                },
                {
                    "role": "user",
                    "content": f"Вопрос пользователя: {request}\nИнформация из базы знаний: {load[0].data}"
                }],

            temperature=temperature
        )

        answer = result.choices[0].message.content

        logging.info("Ответ от Gemma успешно получен")



    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    return answer
