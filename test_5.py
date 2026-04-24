# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 12:43:57 2026

@author: 33494
"""

from operator import itemgetter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# 1. 唤醒模型与本地知识库
llm = ChatOpenAI(
    api_key="b812d40b228946a894067f9ffd9c45b8.NtpNpBcKHudjqJNz", 
    base_url="https://open.bigmodel.cn/api/paas/v4/",
    model="glm-4-flash"
)
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
vectordb = Chroma(persist_directory="./my_vector_db", embedding_function=embeddings)
retriever = vectordb.as_retriever(search_kwargs={"k": 3})

# 2. 🧠 升级版 Prompt：加入“记忆插槽”
system_prompt = (
    "你是一个严谨的科研助手。请严格基于以下[参考资料]和我们的[历史对话记录]来回答问题。\n"
    "如果你在资料中找不到答案，请直接说不知道，绝对不要凭空捏造。\n\n"
    "[参考资料]：\n{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"), # 👈 魔法就在这里：给历史记忆留个空位
    ("human", "{input}"),
])

# 3. 组装支持记忆的 LCEL 流水线
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# 使用 itemgetter 精准分配输入的数据
rag_chain = (
    {
        "context": itemgetter("input") | retriever | format_docs, # 拿着问题去搜论文
        "input": itemgetter("input"),                             # 把问题原封不动传给大模型
        "chat_history": itemgetter("chat_history")                # 把历史记忆传给大模型
    }
    | prompt
    | llm
    | StrOutputParser()
)

# 4. 🚀 开启无限循环对话引擎！
print("\n" + "="*50)
print("🤖 专属科研助手已上线！(输入 '退出' 结束对话)")
print("="*50 + "\n")

chat_history = [] # 拿一个空列表当做“记事本”

while True:
    user_input = input("👨‍💻 丁同学: ")
    
    # 设置退出开关
    if user_input.strip() == "退出":
        print("🤖 助手: 拜拜！祝你科研顺利！")
        break

    print("🤖 助手正在翻阅资料并思考，请稍候...")
    
    # 运行流水线，把问题和之前的记事本一起扔进去
    response = rag_chain.invoke({
        "input": user_input,
        "chat_history": chat_history
    })
    
    print(f"🤖 助手: {response}\n")
    print("-" * 50)

    # 关键一步：把这一轮的问答抄写到“记事本”上，留给下一轮用
    chat_history.append(("human", user_input))
    chat_history.append(("ai", response))