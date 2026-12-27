"""
RAG 知识库问答项目入口。
    执行流程：
        1. 接收用户问题。
        2. 检索知识库中的相关文本。
        3. 将问题和检索结果交给大模型。
        4. 输出最终答案。
同时提供 FastAPI 服务

本项目执行流程
    1、loader.py 文件加载并分割知识库
    2、retriever.py 将文档向量化并存入 Redis
    3、graph_builder.py 从 Redis 读取文档并构建知识图谱
    4、用户提问，执行三路召回、融合去重和重排
    5、generator.py 将精排后的文档交给大模型生成答案
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from rag.generator import generate_answer, llm
from rag.retriever import build_knowledge_base
from rag.graph_builder import build_knowledge_graph


### 1. 创建 FastAPI 应用对象，负责接收 HTTP 请求
app = FastAPI(title="RAG 知识库问答系统")


### 2. 定义用户请求的数据结构
class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, description="用户提出的问题")

    # ⭐检查用户问题是否只包含空格
    @field_validator("question")    #Pydantic 2 提供的字段校验装饰器
    #当 Pydantic 校验 question 字段时，额外执行下面的 validate_question() 函数
    @classmethod
    def validate_question(cls, value):
        #cls：代表当前的 QuestionRequest 类。value：代表用户实际提交的 question 字段值。
        if not value.strip():
            raise ValueError("用户问题不能为空。")

        return value.strip()


### 3. 定义知识库初始化函数
def initialize_knowledge_base():
    """
    统一初始化知识库。
    执行流程：
        1. 调用 build_knowledge_base()，解析、切分原始文件并写入 Redis。
        2. 调用 build_knowledge_graph(llm)，从 Redis 读取文档并构建知识图谱。

    注意：
        该函数只在首次建立知识库或需要重建知识库时执行。
        不要在每次用户提问时重复执行。
    """

    # 3.1 将知识库文档解析、切分并写入 Redis 向量库
    vector_store = build_knowledge_base()
    print("Redis 向量知识库建立成功！")

    # 3.2 从 Redis 读取已经保存的 Document 文档块，构建知识图谱
    graph = build_knowledge_graph(llm)
    print("知识图谱构建成功！")

    return vector_store, graph


### 4. 定义 RAG 问答入口函数
def rag_qa(question: str) -> str:
    """接收用户问题，返回知识库问答结果。"""

    # 调用生成模块，内部会完成检索和大模型回答
    answer = generate_answer(question)

    return answer


### 5. 定义 GET 接口，返回项目介绍
@app.get("/")
def root():
    return {"introduce": "welcome to RAG System"}


### 6. 定义 POST 接口，接收用户问题并返回知识库回答
@app.post("/ask",summary="RAG知识库问答")
def rag_endpoint(request: QuestionRequest):

    # 获取用户提交的问题
    question = request.question

    # ⭐调用 RAG 问答函数，并处理执行过程中出现的异常
    try:
        answer = rag_qa(question)

    except ValueError as e:
        # ⭐请求内容或输入参数不合法，返回 HTTP 400
        raise HTTPException(
            status_code=400,
            detail=str(e)
        ) from e

    except RuntimeError as e:
        # ⭐RAG 内部执行失败，返回 HTTP 500
        raise HTTPException(
            status_code=500,
            detail=str(e)
        ) from e

    except Exception as e:
        # ⭐兜底处理未预料到的异常，返回 HTTP 500
        raise HTTPException(
            status_code=500,
            detail="服务器内部错误。"
        ) from e

    # 将答案作为 JSON 数据返回
    return {"question": question, "answer": answer}


### 7. 直接运行当前文件时，启动 FastAPI 服务
if __name__ == "__main__":
    import uvicorn

    # 启动 FastAPI 服务，允许本机浏览器访问
    uvicorn.run(app, host="127.0.0.1", port=8000)
"""
⭐ P02 RAG 知识库问答系统执行流程

## 1、知识库构建阶段（提前执行一次）

原始知识库文件
    ↓
Loader（文档解析、文本切分）
    ↓
Retriever（Embedding 向量化）
    ↓
Redis（保存文档块和向量）
    ↓
Graph Builder（LLM 抽取知识三元组）
    ↓
NetworkX（构建知识图谱并保存 JSON）

## 2、用户提问阶段（每次提问执行）

用户提交问题
    ↓
FastAPI（接收 /ask 请求）
    ↓
三路检索
    ├── Redis 向量检索（语义检索）
    ├── BM25 检索（关键词检索）
    └── 知识图谱检索（实体、关系检索）
    ↓
Fusion（合并三路结果、去重）
    ↓
Reranker（相关性打分、重新排序、筛选 Top 3）
    ↓
Generator（将问题和文档块交给 LLM）
    ↓
LLM（生成最终答案）
    ↓
FastAPI（返回答案）
"""
