from sqlalchemy import Column, Integer, Text, JSON
from sqlalchemy.orm import declarative_base
from pgvector.sqlalchemy import Vector

Base = declarative_base()

class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    doc_id = Column(Text, nullable=False)
    chunk_id = Column(Integer, nullable=False)
    text = Column(Text, nullable=False)
    metadata_json = Column(JSON)
    embedding = Column(Vector(384))  # 1536 fits OpenAI embeddings
