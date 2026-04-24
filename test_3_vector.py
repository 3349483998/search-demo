# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 10:53:47 2026

@author: 33494
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. 读取和切割文档（复用你刚才跑通的代码）
print("1. 正在读取和切割文档...")
loader = PyPDFLoader("knowledge.pdf")
pages = loader.load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(pages)

# 2. 载入“翻译官”：把中文文本变成数学向量 (Embedding)
print("2. 正在加载 Embedding 向量模型 (首次运行需联网下载，大概几十MB，请耐心等待)...")
# 我们选用 BAAI (北京智源) 开源的业界顶尖中文向量模型
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

# 3. 建立并保存向量数据库
print("3. 正在将 198 个文本块存入 Chroma 向量数据库...")
# 指定数据库保存在本地的哪个文件夹里
db_directory = "./my_vector_db"

vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=db_directory
)

print(f"\n✅ 搞定！你的私人知识库已经建好了！")
print(f"快去项目目录里看看，是不是多了一个叫 {db_directory} 的文件夹？")