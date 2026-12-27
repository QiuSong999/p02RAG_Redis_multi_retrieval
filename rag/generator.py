"""
模块分工：
    loader.py：读取知识库并切分文本。
    retriever.py：将文档存入 Redis，并提供向量检索功能。
    fusion.py：执行三路召回，并融合去重。
    reranker.py：对融合后的文档进行相关性精排。
    generator.py：将精排后的文档和问题交给大模型生成答案。
"""
"""
大模型答案生成模块。
    主要职责：
        1. 接收用户问题。
        2. 接收检索到的知识库文档。
        3. 将问题和文档交给大模型。
        4. 返回大模型生成的答案。
"""


import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from langchain_core.runnables import RunnablePassthrough

from langchain_core.runnables import RunnableLambda
# 用于把普通 Python 函数包装成 LangChain 的 Runnable 对象

from rag.fusion import fusion_retrieve_documents
from rag.reranker import rerank_documents


load_dotenv()       # 读取 .env 中的环境变量


### 1. 创建聊天模型对象

# ⭐获取 API Key
api_key = os.getenv("dashscope_api_key")

# ⭐检查 API Key 是否配置
if not api_key:
    raise ValueError("未配置 dashscope_api_key，请检查 .env 文件。")

# ⭐创建大模型对象
try:
    llm = ChatOpenAI(
        model="qwen3.8-flash",
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
except Exception as e:
    raise RuntimeError(f"大模型对象初始化失败：{e}") from e


### 2. 把 fusion.py 定义的融合函数和 reranker.py 定义的精排函数包装成 LangChain 的 Runnable 对象，
# 并将它命名为 retriever，供后面的 LCEL Chain 使用

"""
⭐使用 RunnableLambda 将普通 Python 函数包装成 Runnable 对象，供 LCEL 链调用。

用户问题
    ↓
fusion_retrieve_documents()：执行三路召回和融合去重
    ↓
rerank_documents()：对融合后的文档进行相关性精排，返回 Top 3
    ↓
返回精排后的 Document 列表
"""
retriever = RunnableLambda(
    lambda question: rerank_documents(
        question=question,
        documents=fusion_retrieve_documents(
            question=question,
            k=2,
        ),
        top_n=3,
    )
)
"""
question
    ↓
fusion_retrieve_documents(question, k=2)
    ↓
得到融合去重后的 Document 列表
    ↓
rerank_documents(question, documents, top_n=3)
    ↓
得到精排后的 Top 3 Document 列表
    ↓
format_docs(docs)
    ↓
得到 context 字符串
"""


### 3. 创建提示词模板

prompt = ChatPromptTemplate.from_template(
    """
    你是一个知识库问答助手。
    请根据知识库资料回答用户的问题。
    如果资料中没有相关信息，请明确说明，不要编造答案。

    知识库资料：
    {context}

    用户问题：
    {question}
    """
)


### 4. 定义文档格式化函数：提取检索到的Document对象的content正文部分传给LLM，避免把 metadata 等信息传给大模型

def format_docs(docs):  # docs是要上传的检索到的Document对象，它是一个 list[Document]

    # ⭐检查检索结果是否为空
    # 如果 Rerank 后没有返回文档，就不再继续调用大模型。
    if not docs:
        raise ValueError("检索结果为空，无法生成答案。")

    # ⭐检查文档内容是否有效
    # 确保每个 Document 对象都有有效的 page_content。
    for doc in docs:
        if not isinstance(doc.page_content, str) or not doc.page_content.strip():
            raise ValueError("检索结果中存在空文档或无效的文档内容。")

    return "\n\n".join(doc.page_content for doc in docs)
        # doc.page_content for doc in docs：生成器表达式，用于遍历 docs，每次取出一个Document的正文
        # "\n\n"：连续两个换行符，通常用于在两段文本之间空一行。
"""
⭐⭐⭐
用法：'连接符'.join(可迭代对象)
    把一个可迭代对象（比如列表、元组）里的所有字符串元素，用指定的字符串连接起来

    # 用空字符串连接（直接拼在一起）
        words = ["我", "喜欢", "吃", "苹果"]
        result = "".join(words)
        print(result)  # 输出: 我喜欢吃苹果

    # 用逗号连接
        result2 = ",".join(words)
        print(result2) # 输出: 我,喜欢,吃,苹果

    # 用换行符连接
        result3 = "\n".join(["第一行", "第二行"])
        print(result3)
            # 输出:
            # 第一行
            # 第二行
"""


rag_chain = (
    {
        # 将用户问题传给检索函数，并把检索到的 Document 列表格式化成文本。
        "context": retriever | format_docs,     # context为经过三路召回、Fusion融合去重、Rerank精排后的文档内容（文本格式）

        # format_docs 是普通函数，可以直接写在 LCEL 的 | 后面，由 LangChain 自动转换为 Runnable。
        "question": RunnablePassthrough(),  # 原样保留用户问题，作为提示词中的 question。
    }
    | prompt        # 上面的字典 context 和 question 是提示词模板中的变量
    | llm
)
"""
为啥都是在chain中，retrieve_documents函数需要包装成Runnable，而format_docs函数不需要 ？

retrieve_documents 处在链条的最前端：
它需要接收用户问题，并且需要额外指定 k=2。
因此使用 RunnableLambda 包装匿名函数，明确指定参数传递关系。

format_docs 处在链条的中间：
它紧跟在 retriever 后面，上一步输出的 list[Document] 可以直接传给 format_docs(docs)，
所以 LangChain 允许普通 Python 函数直接放在 LCEL 的 | 链中，由框架自动转换为 Runnable。
"""


### 5. 定义答案生成函数
def generate_answer(question: str) -> str:
    """输入用户问题，返回 RAG 生成的答案。"""

    # 5.1 检查用户问题
    if not isinstance(question, str) or not question.strip():
        raise ValueError("用户问题必须是非空字符串。")

    # ⭐5.2 调用 RAG Chain，执行检索、精排、文档格式化和大模型生成
    try:
        response = rag_chain.invoke(question)

    except Exception as e:
        # ⭐统一处理 RAG Chain 执行过程中出现的异常
        # 包括检索失败、没有有效文档、提示词处理失败以及大模型调用失败。
        raise RuntimeError(f"RAG 答案生成失败：{e}") from e

    # ⭐5.3 检查大模型返回的答案
    if not isinstance(response.content, str) or not response.content.strip():
        raise RuntimeError("大模型未返回有效答案。")

    return response.content
"""
用户问题
    ↓
generate_answer()
    ↓
检查用户问题是否合法
    ↓
rag_chain.invoke(question)
    ↓
三路召回 → 融合去重 → Rerank 精排
    ↓
format_docs()
    ↓
检查文档是否为空、内容是否有效
    ↓
prompt
    ↓
LLM
    ↓
检查模型返回答案
    ↓
返回答案
"""


if __name__ == '__main__':
    print(generate_answer("公司员工结婚，公司会发多少结婚礼金？"))