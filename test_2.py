# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 10:26:25 2026

@author: 33494
"""

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. 加载你的专属 PDF 文档
pdf_path = "knowledge.pdf"  # 确保你的PDF名字和这个一样
print(f"正在读取文档: {pdf_path} ...")
loader = PyPDFLoader(pdf_path)
pages = loader.load()
print(f"✅ 成功！这篇文档一共有 {len(pages)} 页。\n")

# 2. 把长文档“切碎”（因为大模型一次看不了太长的字数）
print("正在把文档切成适合大模型阅读的小块...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,    # 每块大约 500 个字
    chunk_overlap=50   # 块与块之间重叠 50 个字，防止一句话被从中间硬生生切断
)
chunks = text_splitter.split_documents(pages)

print(f"✅ 切割完成！整篇文档被切成了 {len(chunks)} 个小文本块。")
print("-" * 30)
print("展示第一块的内容看看：\n", chunks[0].page_content)