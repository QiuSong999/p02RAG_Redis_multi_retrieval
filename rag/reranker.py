#⭐对前面三路召回、融合去重得到的 Document 进行相关性重新评分和排序，把最符合用户问题的文档排在前面。
#⭐Retriever 负责召回，Fusion 负责融合去重，Rerank 负责相关性精排，Top K 负责截取最相关的文档，最后交给 LLM 生成答案。
"""
Rerank（重排序 / 精排）
1、作用
    对多路召回、融合去重后的 Document 进行相关性评分，按照与用户问题的相关程度从高到低重新排序。
2、为什么需要 Rerank？⭐⭐⭐
    （1） 提高检索准确性：召回阶段只是尽可能找到相关文档，不保证每个文档都真正相关。Rerank 可以进一步筛选出最相关的文档。
    （2） 减少无用信息：过滤相关性较低的文档，避免将大量无关内容发送给大模型。
    （3） 降低 Token 消耗：减少 LLM 输入的上下文长度，从而降低调用成本。
    （4） 提高回答质量：给大模型提供更精准的上下文，减少无关信息干扰。

假设用户问问题：央视国际网络无锡有限公司的注册资本是多少？
召回了5 个 Document：
    Document	内容	                    对回答的帮助
    D1	       公司注册资本 5000 万元	    非常有用
    D2	       公司成立于 2011 年	        没什么帮助
    D3	       公司有 12 个一级部门	    没什么帮助
    D4	       公司历年获得的奖项	        没什么帮助
    D5	       公司视频业务介绍	        没什么帮助
1、如果全部发送给大模型
LLM 收到 5 个 Document，需要从里面找到注册资本信息。
它当然能找到，但另外 4 个 Document 基本是无用信息。

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
用户问题（Query）
      ↓
融合去重后的 Document 列表
      ↓
Rerank 模型计算相关性分数
      ↓
按照分数从高到低排序
      ↓
选取 Top K（例如 Top 3）
      ↓
将最相关的 Document 交给 LLM
      ↓
生成最终回答
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
模块	                作用
Retriever（召回）	尽可能找出相关文档
Fusion（融合）	    合并多路召回结果，并删除重复文档
Rerank（精排）	    对文档重新评分，按照相关性排序
Top K	            从排序结果中选取前 K 个文档
"""
"""
RAG 三种检索方式：

## 1、三种检索方式的作用
三种检索方式的目的相同：从知识库中找到与用户问题相关的 Document 文档块。
但是，它们寻找资料的依据不同。

### 1.1、Redis 向量检索（Vector Search）
    - 原理： 将用户问题和知识库文本转换成向量，通过计算向量相似度寻找相关内容。
    - 检索依据： 语义相似度。
    - 主要作用： 找到意思相近、表达方式不同的文本。
    - 优势：不要求用户问题和知识库使用完全相同的关键词。

    示例：
        知识库：
            员工因患病需要请假，应提交病假申请。
        用户问题：
            员工生病了怎么请假？
        虽然两段文字使用的词语不同，但是表达的意思相近，向量检索可以找到相关内容。

### 1.2、BM25 关键词检索
    - 原理： 对文本进行分词，根据关键词匹配情况和词语重要程度计算相关性得分。
    - 检索依据： 关键词匹配。
    - 主要作用： 找到包含用户问题中重要关键词的文档。
    - 优势： 适合检索具体名称、专业术语和关键词。

    当前项目使用 jieba.lcut 进行中文分词。
    
    示例：
        知识库：
            员工申请病假，需要提供医院诊断证明。
        
        用户问题：
            病假需要提供什么证明？
        
        BM25 根据“病假”“证明”等关键词寻找相关文本。

### 1.3、知识图谱检索（Knowledge Graph Search）
    - 原理： 根据用户问题匹配知识图谱中的实体，再通过实体之间的关系找到相关文档。
    - 检索依据： 实体和关系。
    - 主要作用： 利用知识之间的关联关系查找相关内容。
    - 优势： 适合查询实体属性、实体之间的关系以及结构化事实。

    知识图谱中有:

            员工
             ↓
            享有
             ↓
           婚假 3 天

    用户询问：公司员工享有几天婚假？
        知识图谱通过实体「员工」匹配相关关系，找到对应的 segment_id，
        再根据 segment_id从 Redis 找回原始 Document。

## 2、三种检索方式的区别
    ______________________________________________________________________
     对比          向量检索                BM25                知识图谱     
     检索依据      语义相似度            关键词匹配           实体和关系     
     核心技术      Embedding            BM25 算法         NetworkX 图结构     
     是否需要分词   不一定                需要              当前代码直接匹配实体     
     擅长场景      同义表达、语义相近      专业术语、关键词    实体属性、关系查询     
     检索结果      Document             Document         Document     
    ______________________________________________________________________

## 3、为什么要使用三种检索方式？
单一检索方式存在局限：
    - 向量检索：可能找不到关键词非常具体的内容。
    - BM25：可能找不到表达方式不同、但语义相近的内容。
    - 知识图谱：依赖已经抽取和构建好的实体及关系，无法覆盖所有普通文本。
因此，使用三种检索方式，从不同角度寻找相关文档，降低漏检概率。

## 4、三种检索方式如何配合？
                  用户问题
                     ↓
          ┌──────────┼──────────┐
          ↓          ↓          ↓
       向量检索     BM25      知识图谱
          ↓          ↓          ↓
       Document   Document   Document
          └──────────┼──────────┘
                     ↓
                  Fusion
                  融合去重
                     ↓
                 Reranker
                  重排序
                     ↓
                    LLM
                  生成答案
## 5、核心概念总结
    三种检索方式不是三种答案生成方式，而是三种不同的知识查找方式。
        - 向量检索：从语义角度找资料。
        - BM25：从关键词角度找资料。
        - 知识图谱：从实体关系角度找资料。
        - Fusion：融合三路检索结果，并进行去重。
        - Reranker：对融合后的文档重新排序，优先保留与问题更相关的内容。
        - LLM：根据最终检索到的资料生成答案。

    最终目的：让大模型获得更相关、更准确的知识库资料，提高 RAG 问答质量。
"""
#⭐⭐⭐重排模型（Reranker）就是根据用户问题和候选 Document 的正文，计算两者之间的相关性得分，然后按得分从高到低排序，保留最相关的文档
# Rerank 不是为了让大模型能够回答问题，而是为了让大模型只接收更有价值的参考资料。


### 1、导入依赖
import os
from pathlib import Path
import math  # 检查相关性分数是否为有效数值

import httpx
from dotenv import load_dotenv
from langchain_core.documents import Document


### 2、读取项目配置
# 获取项目根目录
project_dir = Path(__file__).resolve().parent.parent

# 加载项目根目录下的 .env 文件
load_dotenv(project_dir / ".env")

# 获取阿里云百炼 API Key
api_key = os.getenv("dashscope_api_key")

# 北京地域业务空间 ID
workspace_id = os.getenv("DASHSCOPE_WORKSPACE_ID")

# Rerank 模型名称
rerank_model = "qwen3.7-text-rerank"

# 北京地域 Rerank API 地址
rerank_url = (
    f"https://{workspace_id}.cn-beijing.maas.aliyuncs.com"
    "/compatible-api/v1/reranks"
)



### 3、Rerank 精排
#⭐把三路融合后的候选文档发送给阿里云 Rerank 模型，让模型判断每篇文档与用户问题的相关程度，然后按照相关性排序，最后返回 Top 3 文档
def rerank_documents(
            question: str,              #上传用户的问题
            documents: list[Document],  #上传三路融合去重后的候选 Document 列表
            top_n: int = 3,             #三路融合去重后的全部候选 Document 中，经过 Rerank 评分排序，最多保留 3 个
            min_score: float = 0.3,    # 最低相关性分数，低于该分数的文档直接过滤
    ) -> list[Document]:    #如果只有 2 个达到标准，就返回 2 个。如果没有达到标准的，就返回空列表。
    """
    使用 Rerank 模型对候选文档进行相关性评分和排序。
    参数：
        question：用户问题
        documents：三路融合去重后的候选文档列表
        top_n：最终保留的文档数量
    返回：
        按相关性得分从高到低排列的 Document 列表
    """

    ## 3.1 检查用户输入
    if not isinstance(question, str) or not question.strip():
        raise ValueError("用户问题必须是非空字符串。")

    # ⭐新增：检查 top_n 是否为大于 0 的整数
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        raise ValueError("top_n 必须是大于 0 的整数。")

    # ⭐新增：检查 min_score 是否为有效数值
    if (
        not isinstance(min_score, (int, float))
        or isinstance(min_score, bool)
        or not math.isfinite(min_score)
    ):
        raise ValueError("min_score 必须是有效数值。")

    if not 0 <= min_score <= 1:
        raise ValueError("min_score 必须在 0 到 1 之间。")

    ## 3.2 如果没有候选文档，直接返回空列表
    if not documents:
        return []

    ## 3.3 检查 API Key 和业务空间 ID
    if not api_key:
        raise ValueError("没有读取到 DASHSCOPE_API_KEY，请检查 .env 文件")

    if not workspace_id:
        raise ValueError("没有读取到 DASHSCOPE_WORKSPACE_ID，请检查 .env 文件")

    ## 3.4 提取每个 Document 对象的正文
    # ★只提取正文，没有把 Document对象的 metadata 一起发送给模型
    document_texts = [
        document.page_content
        for document in documents
    ]

    ## 3.5构造 API 请求参数
    #⭐payload 就是准备发送给阿里云 Rerank 模型的请求数据。它是一个 Python 字典，里面装着模型进行精排所需要的信息
    # 构造 API 请求参数
    payload = {
        "model": rerank_model,
        "query": question,
        "documents": document_texts,
        "top_n": len(documents),
    }
    """
    例如：
        payload = {
                   "model": "qwen3-rerank",
                   "query": "央视网的注册资本是多少？",
                   "documents": [                                   #⭐前面检索到的Document对象的文本列表
                                 "央视网注册资本为5000万元。",          #第1个Document对象的文本部分
                                 "央视网曾获得多个新闻传播领域的奖项。",   #第2个Document对象的文本部分
                                 ……
                                ],
                   "top_n": 3,
                   "return_documents": True
                    }
    """

    ## 3.6 设置请求头
    headers = {
        "Authorization": f"Bearer {api_key}",   #⭐Authorization：身份认证,api key
        "Content-Type": "application/json",     #⭐数据格式：告诉服务器发送过来的请求数据是 JSON 格式
    }

    ## 3.7 调用阿里云百炼 Rerank API
    # ⭐通过 httpx.post() 发送 HTTP POST 请求，将用户问题和候选文档发送给阿里云 Rerank API，
    # ⭐间接调用 Rerank 模型进行相关性评分和排序
    try:
        response = httpx.post(
            url=rerank_url,     #请求地址
            headers=headers,    #请求头：包含API Key 身份认证信息和请求数据的格式（JSON）
            json=payload,       #请求体：指定发送的问题和候选文档
            timeout=60.0,       #请求超时时间
        )   #⭐返回的是一个 httpx.Response 响应对象

    # ⭐新增：处理 HTTP 请求超时异常
    except httpx.TimeoutException as e:
        raise RuntimeError(f"Rerank API 请求超时：{e}") from e

    # ⭐新增：处理网络连接等 HTTP 请求异常
    except httpx.RequestError as e:
        raise RuntimeError(f"Rerank API 请求失败：{e}") from e
    """
    返回的是一个 httpx.Response 响应对象,其属性有
    ——————————————————————————————————————————————
         属性                      内容
    response.status_code     HTTP 状态码，例如 200
    response.headers         HTTP 响应头
    response.text            响应正文的字符串形式
    response.content         响应正文的字节形式
    ——————————————————————————————————————————————
    
    里面的格式大致：
        {
        "results": [
            {
                "index": 0,
                "relevance_score": 0.98,
                "document": {
                    "text": "央视网注册资本为5000万元。"
                }
            },
            {
                "index": 2,
                "relevance_score": 0.85,
                "document": {
                    "text": "央视网的注册资本信息为5000万元。"
                }
            },
            {
                "index": 1,
                "relevance_score": 0.12,
                "document": {
                    "text": "央视网曾获得多个新闻传播领域的奖项。"
                }
            }
        ]
    }
    """

    # 打印阿里云返回的 HTTP 状态码
    print("HTTP 状态码：", response.status_code)

    # 只有请求失败时，才打印错误详情
    if response.status_code != 200:
        print("错误详情：", response.text)

    ## 3.8 如果 API 返回错误状态码，抛出异常
    # response.raise_for_status()
    # 打印阿里云返回的 HTTP 状态码
    try:
        # 如果 API 返回错误状态码，抛出异常
        response.raise_for_status()
        """
        raise_for_status()：检查 HTTP 状态码，如果是错误状态，就抛出异常
        等价于：（自己判断状态）
            if response.status_code != 200:
                raise ValueError("HTTP 请求失败")
        """

    # ⭐新增：捕获 HTTP 4xx、5xx 状态码异常
    except httpx.HTTPStatusError as e:
        raise RuntimeError(
            f"Rerank API 返回 HTTP 错误：{e.response.status_code}，"
            f"错误详情：{e.response.text}"
        ) from e

    ## 3.9 获取 API 返回的 JSON 数据
    try:
        result = response.json()
        #⭐.json()：将服务器返回的 JSON 格式响应数据解析为 Python 字典或列表

    # ⭐新增：处理 JSON 解析失败
    except ValueError as e:
        raise RuntimeError(f"Rerank API 返回的 JSON 数据格式错误：{e}") from e

    # ⭐新增：检查 API 返回的数据是否为字典
    if not isinstance(result, dict):
        raise RuntimeError("Rerank API 返回的数据格式错误：预期为字典。")

    ## 3.10 获取排序结果列表
    rerank_results = result.get("results")
        #得到的是：Rerank 模型返回的排序结果列表（list）
    """
    例如## 3.8得到字典：
        result = {
                  "results": [
                               {"index": 0, "relevance_score": 0.95},
                               {"index": 1, "relevance_score": 0.72},
                               {"index": 2, "relevance_score": 0.61}
                              ]
                  }
    本rerank_result则是获取它的值：
        rerank_results = [
                           {"index": 0, "relevance_score": 0.95},
                           {"index": 1, "relevance_score": 0.72},
                           {"index": 2, "relevance_score": 0.61}
                         ]

    """

    # ⭐新增：检查 results 字段是否存在，以及是否为列表
    if not isinstance(rerank_results, list):
        raise RuntimeError("Rerank API 返回的数据缺少有效的 results 列表。")

    ## 3.11 根据模型返回的 index 找回原始 Document
    reranked_documents = []

    for item in rerank_results:

        # ⭐新增：检查当前排序结果是否为字典
        if not isinstance(item, dict):
            raise RuntimeError("Rerank API 排序结果格式错误：单条结果不是字典。")

        ## 3.12 获取当前文档在原始 documents 列表中的位置
        index = item.get("index")

        # ⭐新增：检查 index 是否有效
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index >= len(documents)
        ):
            raise RuntimeError(f"Rerank API 返回了无效的文档 index：{index}")

        ## 3.13 获取当前文档的相关性得分
        relevance_score = item.get("relevance_score")

        # ⭐新增：检查相关性分数是否有效
        if (
            not isinstance(relevance_score, (int, float))
            or isinstance(relevance_score, bool)
            or not math.isfinite(relevance_score)
        ):
            raise RuntimeError(
                f"Rerank API 返回了无效的相关性分数：{relevance_score}"
            )

        ## 3.14 过滤低于最低相关性分数的 Document
        if relevance_score < min_score:
            continue

        ## 3.15 找回对应的 Document 对象
        document = documents[index]

        ## 3.16 保存 Rerank 评分到 Document 的 metadata
        document.metadata["rerank_score"] = relevance_score

        ## 3.17 将符合条件的 Document 添加到结果列表
        reranked_documents.append(document)

        ## 3.18 达到 Top N 数量后停止添加
        if len(reranked_documents) >= top_n:
            break

    ## 3.19 返回最终筛选、排序后的 Document 列表
    # ⭐新增：return 必须放在 for 循环外面，否则只会处理第一条排序结果
    return reranked_documents


"""
① 函数输入
question + documents + top_n + min_score
用户问题 + 原始 Document 对象列表
+ 最终最多保留数量 + 最低相关性分数
    ↓
检查输入参数是否合法
    ↓
如果没有候选文档，直接返回空列表
    ↓
② 提取正文
document_texts
Document 对象 → 字符串列表
    ↓
③ 调用阿里云 Rerank API
发送用户问题 + 候选文档正文
模型计算相关性并对全部候选文档评分、排序
    ↓
④ 获取排序结果
rerank_results
得到 index + relevance_score
    ↓
⑤ 遍历排序结果，过滤低分文档
判断 relevance_score 是否达到 min_score
低于最低分数 → 跳过
达到最低分数 → 继续处理
    ↓
⑥ 找回原始 Document
根据 index 找回原始 Document 对象
添加 rerank_score 到 metadata
    ↓
⑦ 限制最终返回数量
最多保留 top_n 篇 Document
    ↓
⑧ 函数最终返回
reranked_documents
经过最低分数过滤、按相关性排序的 Document 对象列表

异常分支：
HTTP 请求超时或网络连接失败
    ↓
抛出 RuntimeError

HTTP 状态码异常
    ↓
抛出 RuntimeError

JSON 解析失败或响应字段异常
    ↓
抛出 RuntimeError
"""





