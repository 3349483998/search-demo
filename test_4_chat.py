# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 10:56:01 2026

@author: 33494
"""

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# 1. 唤醒大模型大脑 (智谱)
llm = ChatOpenAI(
    api_key="b812d40b228946a894067f9ffd9c45b8.NtpNpBcKHudjqJNz",  # 🚨 记得换成你之前申请的密钥
    base_url="https://open.bigmodel.cn/api/paas/v4/",
    model="glm-4-flash"
)

# 2. 唤醒本地记忆库
print("1. 正在连接本地知识库...")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
vectordb = Chroma(persist_directory="./my_vector_db", embedding_function=embeddings)
retriever = vectordb.as_retriever(search_kwargs={"k": 3})

# 3. 设定 Agent 的“人设”和规则
print("2. 正在给大模型装配背景知识...")
system_prompt = (
    "你是一个严谨的科研助手。请严格基于以下提供的[参考资料]来回答用户的问题。\n"
    "如果你在资料中找不到答案，请直接回答'根据提供的资料，我无法回答该问题'，绝对不要凭空捏造。\n\n"
    "[参考资料]：\n{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

# 4. 🚀 核心大换血：使用最先进的 LCEL 引擎流水线 (完全抛弃旧版的 chains)
# 定义一个把检索到的文本块拼接在一起的小工具
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 使用像流水线一样的 | (管道符) 把所有环节丝滑串联
rag_chain = (
    {"context": retriever | format_docs, "input": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# 5. 见证奇迹：向它提问！
question = "请用一段话总结一下，这篇论文主要提出了什么校正方法？有什么优势？" 

print(f"\n你的问题: {question}")
print("AI 正在翻阅你的知识库碎片，请稍候...\n")

# 运行全新流水线
response = rag_chain.invoke(question) 

print("🤖 专属科研助手回复：")
print("-" * 40)
print(response) # LCEL 架构下，直接输出就是最干净的文字
print("-" * 40)