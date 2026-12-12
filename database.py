import os

from sqlalchemy import create_engine
from dotenv import load_dotenv
from sqlalchemy.orm import sessionmaker, DeclarativeBase

load_dotenv()


DATABASEURL = os.getenv("DATABASE_URL")



if DATABASEURL is None:

    raise RuntimeError("В файле .env отсутствует подключение к базе")

engine = create_engine(DATABASEURL)



SessionLocal = sessionmaker(

    bind=engine,
    autoflush=False,
    autocommit=False,
)

class Base(DeclarativeBase):
    pass