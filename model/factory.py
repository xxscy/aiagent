from abc import ABC,abstractmethod
from typing import Optional
from langchain_community.chat_models.tongyi import ChatTongyi,BaseChatModel
from langchain_core.embeddings import Embeddings
from langchain_community.embeddings import DashScopeEmbeddings
from utils.config_handler import rag_conf

class BasemodelFactory(ABC):
    @abstractmethod
    def genernate(self) -> Optional [Embeddings | BaseChatModel]:
        pass


class ChatModelFactory(BasemodelFactory):
    def genernate(self) -> Optional [Embeddings | BaseChatModel]:
        return ChatTongyi(model=rag_conf['chat_model_name'])


class EmbeddingsFactory(BasemodelFactory):
    def genernate(self) -> Optional [Embeddings | BaseChatModel]:
        return DashScopeEmbeddings(model=rag_conf['embedding_model_name'])


chat_model = ChatModelFactory().genernate()
embed_model = EmbeddingsFactory().genernate()