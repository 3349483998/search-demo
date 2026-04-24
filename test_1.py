# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 09:19:59 2026

@author: 33494
"""

from langchain_openai import ChatOpenAI

# 1. 组装你的大模型引擎
# DeepSeek 的接口是完全兼容 OpenAI 的，所以我们用 ChatOpenAI 模块来调用它
llm = ChatOpenAI(
    api_key="b812d40b228946a894067f9ffd9c45b8.NtpNpBcKHudjqJNz", 
    base_url="https://open.bigmodel.cn/api/paas/v4/", # 告诉代码去 DeepSeek 的服务器找，而不是美国的 OpenAI
    model="glm-4-flash" # 使用深度求索的对话模型
)

# 2. 像跟人说话一样给它发指令
print("正在呼叫大模型，请稍候...\n")
response = llm.invoke("你好，我是刚转行做 AI Agent 开发的丁同学，请用一句话跟我打个招呼。")

# 3. 打印它的回答
print("🤖 大模型回复：")
print(response.content)