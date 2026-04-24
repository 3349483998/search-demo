# -*- coding: utf-8 -*-
"""
Created on Fri Apr 24 09:22:30 2026

@author: 33494
"""

import streamlit as st
import tempfile
import os
from operator import itemgetter
from langchain_community.document_loaders import PyPDFLoader, ArxivLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser

# 1. 页面基本设置
st.set_page_config(page_title="全能科研 Copilot", page_icon="🤖", layout="wide")
st.title("🤖 全能科研智能助手 (双擎版)")
st.markdown("---")

# 2. 全局加载底层引擎 (模型和数据库)
@st.cache_resource
def load_base_engine():
    # 🚨 填入真实密钥
    llm = ChatOpenAI(
        api_key="b812d40b228946a894067f9ffd9c45b8.NtpNpBcKHudjqJNz", 
        base_url="https://open.bigmodel.cn/api/paas/v4/",
        model="glm-4-flash"
    )
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")
    vectordb = Chroma(persist_directory="./my_vector_db", embedding_function=embeddings)
    return llm, embeddings, vectordb

llm, embeddings, vectordb = load_base_engine()
retriever = vectordb.as_retriever(search_kwargs={"k": 3})

# 3. 🧠 组装大模型流水线
system_prompt = (
    "你是一个严谨的科研助手。请严格基于以下[参考资料]和[历史记录]回答问题。\n"
    "如果你在资料中找不到答案，请直接说不知道。\n\n"
    "[参考资料]：\n{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {
        "context": itemgetter("input") | retriever | format_docs,
        "input": itemgetter("input"),
        "chat_history": itemgetter("chat_history")
    }
    | prompt
    | llm
    | StrOutputParser()
)

# ==========================================
# 🆕 侧边栏：知识库加料区 (双擎动力)
# ==========================================
with st.sidebar:
    st.header("📚 知识库加料区")
    st.info("给大模型喂入新的知识后，再向它提问！")
    
    # 使用标签页分离开两个功能
    tab1, tab2 = st.tabs(["📄 上传本地 PDF", "🌐 Arxiv 自动抓取"])
    
    # --- 功能 A：本地拖拽上传 ---
    with tab1:
        uploaded_file = st.file_uploader("选择一个 PDF 文件", type="pdf")
        if st.button("开始解析本地文档") and uploaded_file is not None:
            with st.spinner("正在读取并切分 PDF..."):
                # 把网页收到的文件暂存到本地
                temp_dir = tempfile.mkdtemp()
                temp_path = os.path.join(temp_dir, uploaded_file.name)
                with open(temp_path, "wb") as f:
                    f.write(uploaded_file.getvalue())
                
                # 读取 -> 切分 -> 存入 Chroma
                loader = PyPDFLoader(temp_path)
                docs = loader.load()
                splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
                chunks = splitter.split_documents(docs)
                vectordb.add_documents(chunks)
                st.success(f"成功！已将 {len(chunks)} 块知识存入大脑！")

    # --- 功能 B：Arxiv 自动抓取 ---
    with tab2:
        arxiv_query = st.text_input("输入英文研究方向 (如: Object Detection)")
        if st.button("去学术库抓取新论文") and arxiv_query:
            with st.spinner("正在跨海抓取最新文献..."):
                # 自动联网搜索并下载前 2 篇相关论文
                loader = ArxivLoader(query=arxiv_query, load_max_docs=2)
                docs = loader.load()
                splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
                chunks = splitter.split_documents(docs)
                vectordb.add_documents(chunks)
                st.success(f"成功抓取！已将 {len(chunks)} 块前沿知识存入大脑！")

# ==========================================
# 主界面：聊天交互区 (保持不变)
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = [] 
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [] 

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("向科研助手提问（例如：总结刚上传论文的核心方法）"):
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    with st.chat_message("assistant"):
        with st.spinner("🧠 正在翻阅文献并思考..."):
            response = rag_chain.invoke({
                "input": user_input,
                "chat_history": st.session_state.chat_history
            })
            st.markdown(response)
            
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.session_state.chat_history.append(("human", user_input))
    st.session_state.chat_history.append(("ai", response))