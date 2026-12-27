"""
把知识库和向量存入Redis 向量库；根据用户问题检索相关文本

知识库检索模块。
    主要职责：
        1. 调用 loader.py，读取知识库文件并切分成 Document 文档块。
        2. 使用 Embedding 模型将文档块转换成向量，并将文档及向量存入 Redis 向量库。
        3. 根据用户问题进行向量相似度检索，返回相关的 Document 文档块。
        4. 从 Redis 中读取已经保存的完整 Document 文档块，供 BM25 关键词检索使用。
"""

### 1. 导入所需的模块和对象
import json
from functools import lru_cache     #缓存装饰器,避免重复

from redis import Redis
from redis.commands.search.query import Query

from langchain_core.documents import Document
    #每个 Document 对象主要包含两个部分：
    #   page_content：文档的正文文本；
    #   metadata：文档的附加信息，例如来源、编号、分类等。（source、document_id和segment_id）

from langchain_redis import RedisConfig, RedisVectorStore
    # RedisConfig：用于配置 Redis 向量存储，例如 Redis 地址、索引名称等。
    # RedisVectorStore：LangChain 提供的 Redis 向量存储类，负责文档向量化后的存储，以及后续的相似度检索。

from rag.loader import load_knowledge   #★导入加载、切分知识库的函数。返回切分后的Document列表
from rag.embedding import embeddings    #导入向量模型

from langchain_community.retrievers import BM25Retriever    # BM25关键词检索器类
import jieba        # BM25关键词召回中，对知识库文档和用户问题进行中文分词
from redis.exceptions import RedisError


### 2. 创建 Redis 配置对象（配置的时候都指定了索引名）
config = RedisConfig(
    index_name="p02RAGRedis_knowledge",      #⭐指定本项目使用的向量索引名称(自动是键名的前缀)
    redis_url="redis://192.168.88.130:6379"  # Redis 服务器的连接地址
)
#如果我们在创建 RedisConfig 时没有显式指定 key_prefix（键名前缀），它就会自动默认将 key_prefix 设置为与 index_name 完全相同
"""
127.0.0.1:6379> keys p02*
p02RAGRedis_knowledge:01M56CX233W8HG7QK7Y74VXJKG     #p02RAGRedis_knowledge是键的前缀
p02RAGRedis_knowledge:01M56CX233W8HG7QK7Y74VXJKF     #输出的整体是键
p02RAGRedis_knowledge:01M56CX233W8HG7QK7Y74VXJKH
p02RAGRedis_knowledge:01M56CX233W8HG7QK7Y74VXJKJ
……
127.0.0.1:6379> FT._LIST
p02RAGRedis_knowledge           #这查看的才是索引，只不过设置索引的后，默认键名前缀和索引保持相同
"""


### 3. 定义创建 Redis 向量存储并写入文档的函数
def build_knowledge_base():
    ## 3.1 调用loader.py 文件中的函数，解析和切分原始文件
    chunks = load_knowledge()

    try:
        ## 3.2 将 chunks 中的 Document 文档块向量化，并存入 Redis 向量数据库的核心操作
        vector_store = RedisVectorStore.from_documents(
            documents=chunks,       # 已经封装好的 Document 文档列表
            embedding=embeddings,   # 使用项目中embedding.py中初始化好的Embedding模型
            config=config,          # 使用config.py文件中指定Redis地址和“本项目的索引名称”
        )
    except Exception as e:
        raise RuntimeError(
            f"知识库构建失败（Redis 写入或 Embedding 向量化失败）：{e}"
        ) from e

    ## 3.3 入库完成后，清理旧缓存，避免继续使用之前读取的文档
    load_documents_from_redis.cache_clear()   #防止后续读取到旧的 Document 缓存。
    get_bm25_retriever.cache_clear()          #防止后续使用基于旧文档创建的 BM25 检索器

    return vector_store
        #⭐返回向量存储对象RedisVectorStore，⭐负责连接和操作刚才存入 Redis 的向量数据


"""⭐ .from_documents() 负责从文档创建并写入向量存储；  .from_existing_index() 负责连接已有索引⭐"""


# 连接 Redis 中已经存在的向量索引index（而不是重新将文档写入 Redis）
# 如果你只想查询知识库，就可以连接已有索引，不必每次重新入库。
### 4. 创建“连接已有Redis向量知识库”的函数
def connect_knowledge_base():
    try:
        ## 4.1 连接已有索引，不重新写入整批文档。
        vector_store = RedisVectorStore.from_existing_index(
            index_name="p02RAGRedis_knowledge",
            embedding=embeddings,
            redis_url="redis://192.168.88.130:6379",
        )
        return vector_store  #返回一个 RedisVectorStore 对象，后续⭐负责连接和操作刚才存入 Redis 的向量数据

    except Exception as e:
        raise RuntimeError(
            f"Redis 向量索引连接失败：{e}"
        ) from e
# 它与前面 build_knowledge_base() 返回的对象类型相同，但用途不同：
    #   - build_knowledge_base()：将文档向量化并写入 Redis。
    #   - connect_knowledge_base()：连接已有索引，供后续检索使用。
"""
⭐⭐⭐
from_existing_index() 用于连接已有索引，不会像 from_documents() 那样重新写入整批文档。
要上传的参数有：
    index_name: 要连接的 Redis 向量索引名称，必须与之前创建索引时的名称一致。
    embedding：Embedding 模型对象，用于将用户的问题转换成向量，
              再与 Redis 中已经存储的文档向量进行相似度检索。
    redis_url：Redis 服务器的连接地址，格式通常为 redis://主机地址:端口。

注意：
    Redis 中必须已经存在对应的索引，否则连接时会报 Unknown index name。
    因此，不能在模块顶层直接执行 from_existing_index()，
    而是将连接操作封装为函数，在真正需要检索时再调用。

    在进行向量检索（无论是通过 RedisVectorStore.from_existing_index 还是其他向量数据库的连接方式）时，
    index_name（索引名）是不可或缺的核心凭证。
    像 Redis（结合 RediSearch 模块）这类向量数据库，它的内部可以同时存放成百上千个不同的业务数据集：
    如果你只告诉数据库：“我要找最相关的文本”，但不告诉它去哪个索引（抽屉）里找，数据库根本不知道该去比对哪一批向量数据。
    只有传入了正确的 index_name（比如你代码里的 "p02RAGRedis_knowledge"），数据库才能瞬间锁定对应的底层 HNSW 向量索引结构，去执行数学相似度计算。
"""

#=======================================================================
#=======================================================================

### 5. 从 Redis 中读取已入库的文档记录，还原为 Document 对象（供 BM25 检索和知识图谱构建使用）
# ⭐Redis 中已经保存了每个文档块的正文和 metadata。
#  这里直接读取 Redis 中的完整记录，不再调用 load_knowledge() 解析和切分原始文件。
"""
两种常见设计
    方案1：从 Redis 等向量数据库读取封装成Document对象（本项目采用的方案）
        优点：
            - 多路检索使用同一份已入库数据。
            - 不需要额外维护一份检索数据来源。
            - 方便统一管理已入库的文档。
        缺点：
            - 需要额外查询 Redis。
            - Redis 不可用时，BM25 和知识图谱也可能无法加载。
            
    方案2：方案2：从本地 knowledge/document_chunks.json 中读取封装成Document对象
        优点：
            - 不需要从 Redis 全量读取文档。
            - 不同检索模块可以独立加载数据。
            - 更容易实现数据备份和恢复。
        缺点：
            - 必须维护不同存储之间的数据一致性。
            - 文档更新、删除时，需要同步更新多个存储。       
"""
@lru_cache(maxsize=1)
def load_documents_from_redis() -> list[Document]:

    try:
        ## 5.1 连接 Redis 服务器
        redis_client = Redis.from_url(
            "redis://192.168.88.130:6379",
            decode_responses=True,
        )   #⭐Redis.from_url()：根据 Redis 连接地址，创建一个 Redis 客户端对象。
            #后续通过它向 Redis 发送查询命令、获取索引信息和读取文档记录

        #创建一个空列表，存放后续从 Redis 中读取并重新封装的 Document 对象
        documents = []

        ## 5.2 获取 Redis 索引中保存的文档记录总数
        total = int(
            redis_client.ft("p02RAGRedis_knowledge").info()["num_docs"]
        )   #⭐.ft("索引名") 是 Redis 客户端用于操作 RediSearch 索引的接口。
            #.info()：获取这个索引的详细信息
        #⭐⭐redis_client.ft("索引名").info()["num_docs"]：获取指定索引文档数量

        ## 5.3 设置每次从 Redis 中读取的文档数量
        batch_size = 100
        offset = 0

        ## 5.4 分页读取 Redis 中的全部文档记录
        while offset < total:

            #从 Redis 的 p02RAGRedis_knowledge 索引中，查询一批文档记录
            search_result = redis_client.ft(
                "p02RAGRedis_knowledge" #⭐.ft("索引名") 是 Redis 客户端用于操作 RediSearch 索引的接口
            ).search(
                Query("*").paging(offset, batch_size)
            )       #返回 Result 搜索结果对象
            """
            Result(
                    docs=[
                          Redis搜索记录对象1,
                          Redis搜索记录对象2,
                          Redis搜索记录对象3
                         ],
                    total=6
                    )
            """

            ## 5.5 将 Redis 中的每条记录还原为 Document 对象
            for item in search_result.docs:     #.docs搜索结果对象中的文档记录列表
                #search_result.docs 就是本次搜索返回的数据，也就是 Redis 中查询到的文档记录列表

                record = item.__dict__      #item：search_result.docs 列表中的一条 Redis 文档记录对象。
                #将 item 这条 Redis 文档记录对象的属性转换成字典，赋值给 record

                #具体的封装成Document对象动作
                # 获取文档正文
                page_content = record[config.content_field]

                # 获取已经保存的 metadata
                metadata_json = record.get("_metadata_json")

                if metadata_json:
                    metadata = json.loads(metadata_json)
                else:
                    # 如果没有 JSON metadata 字段，则从其他字段中还原 metadata
                    metadata = {
                        key: value
                        for key, value in record.items()
                        if key not in (
                            "id",
                            config.content_field,
                            config.embedding_field,
                            "_index_name",
                        )
                        and not key.startswith("_")
                    }

                # 创建 LangChain Document 对象
                document = Document(
                    page_content=page_content,
                    metadata=metadata,
                )

                documents.append(document)

            # 更新下一次读取的起始位置
            offset += batch_size

    except RedisError as e:
        raise RuntimeError(
            f"从 Redis 读取 Document 文档块失败：{e}"
        ) from e

    finally:
        ## 5.6 关闭 Redis 连接
        if "redis_client" in locals():
            redis_client.close()

    # 检查是否成功读取到 Document 文档块
    if not documents:
        raise ValueError(
            "Redis 向量索引中没有读取到 Document 文档块，请先建立知识库。"
        )

    return documents
"""
调用 load_documents_from_redis()
          ↓
连接 Redis 服务器
          ↓
获取索引中的文档记录总数
          ↓
设置分页读取参数
          ↓
循环分页读取 Redis 中的记录
          ↓
遍历每条 Redis 记录
          ↓
提取文档正文 page_content
          ↓
提取并还原 metadata
          ↓
重新封装成 LangChain Document
          ↓
添加到 documents 列表
          ↓
关闭 Redis 连接（finally）
          ↓
检查 documents 是否为空
          ↓
为空：抛出 ValueError 异常
          ↓
不为空：return documents
"""


#=======================================================================
#=======================================================================

#向量检索~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
### 6. 根据用户问题检索相关文档
def retrieve_documents(question: str, k: int = 2) -> list[Document]:
    """
    根据用户的问题，在向量数据库中检索最相关的 k 个文本块。返回的是list[Document]。
    参数解释:
        question (str): 用户的查询问题文本。
        k (int, optional): 返回的最相关文本块数量，默认为 2。

    返回内容:
        list[Document]: 匹配到的 Document 对象列表（包含 page_content 和 metadata）。

    Note (核心机制说明):
        此处的 vector_store 实例在初始化时（无论是通过 from_documents() 写入，
        还是通过 from_existing_index() 加载），就已经与特定的 index_name
        （例如 "p02RAGRedis_knowledge"）进行了强绑定。
        因此，在调用 similarity_search() 时不需要再次传入索引名，
        它会自动去其所属的 Redis 索引命名空间中执行向量相似度计算。
    """
    try:
        ## 6.1 连接 Redis 向量库
        vector_store = connect_knowledge_base()
            # 调用上面函数，连接 Redis 中已经存在的索引，返回 RedisVectorStore 对象
            # 注意：只有索引创建成功后，才能执行这一步。

        ## 6.2 执行相似度检索
        results = vector_store.similarity_search(
            query=question,
            k=k,
        )

        return results      #返回的是检索到的list[Document]

    except Exception as e:
        raise RuntimeError(
            f"Redis 向量检索失败：{e}"
        ) from e


#BM25关键词召回~~~~~~~~~~~~~~~~~~~~~~~~
#⭐⭐BM25 键词召回：根据已经切分好的Document文档块，以及用户输入的 question，进行关键词匹配，找出相关的文档块。
### 7. 根据 Document 文档块列表创建 BM25 检索器
@lru_cache(maxsize=1)
def get_bm25_retriever():
    try:
        ## 7.1 调用上面的函数（获取从Redis里面得到的数据，重新封装成的Document对象）
        documents = load_documents_from_redis()

        ## 7.2 根据全部 Document 文档块创建 BM25 检索器
        bm25_retriever = BM25Retriever.from_documents(
            documents=documents,            #上传所有通过关键字匹配的list[Document]
            preprocess_func=jieba.lcut,     #同时负责对知识库 Document 文档块和用户输入的问题进行中文分词
                #⭐jieba.lcut：对知识库中的 Document 文档块和用户输入的问题进行中文分词，以便 BM25 进行关键词匹配
                #问题分词是在后续调用 bm25_retriever.invoke(用户问题) 时，检索器会自动调用它对问题分词
                #例如：jieba.lcut("公司注册资本多少")，分词结果为["公司", "注册资本", "多少"]
            k=2,                            # k=2：默认返回最相关的 2 个文档块。
        )       #⭐BM25Retriever.from_documents()：把现有的 Document 文档块交给 BM25，建立一个关键词检索器

        #BM25Retriever:是 LangChain 提供的一个 BM25 关键词检索器类。
        #作用是：根据用户问题中的关键词，在list[Document]中查找“关键词”匹配度较高的文本块
        return bm25_retriever

    except Exception as e:
        raise RuntimeError(
            f"BM25 检索器创建失败：{e}"
        ) from e


### 8. 根据用户问题进行 BM25 关键词检索
def bm25_retrieve_documents(question: str, k: int = 2) -> list[Document]:
    try:
        ## 8.1 获取已经创建好的 BM25 检索器
        bm25_retriever = get_bm25_retriever()   #调用上面函数

        ## 8.2 设置本次关键词检索需要返回的文档块数量
        bm25_retriever.k = k    #通过对象属性赋值的方式，修改 bm25_retriever 这个对象的 k 属性

        ## 8.3 invoke() 接收用户问题，返回 BM25 匹配度最高的 Document 文档块
        results = bm25_retriever.invoke(question)
            #⭐BM25检索器.invoke()：检索方法

        return results      #返回的是根据关键词匹配到的list[Document]

    except Exception as e:
        raise RuntimeError(
            f"BM25 关键词检索失败：{e}"
        ) from e


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~



### 9. 单独运行本文件时，测试向量召回和 BM25 关键词召回功能

if __name__ == "__main__":

    vector_store = build_knowledge_base()
    print("Redis向量知识库建立成功！")

    # ### 9.1 测试 Redis 向量召回
    # # 连接 Redis 中已经存在的向量索引。
    # # 注意：这里使用 connect_knowledge_base()，不重新向 Redis 写入文档。
    # vector_store = connect_knowledge_base()
    #
    # # 定义用户问题
    # question = "病假制度 怎么休？"
    #
    # # 使用 Redis 向量库进行语义相似度检索，返回最相关的 2 个 Document 文档块。
    # vector_results = vector_store.similarity_search(
    #     query=question,
    #     k=2,
    # )
    #
    # # 输出向量召回结果
    # print("\n========== Redis 向量召回结果 ==========")
    #
    # for index, result in enumerate(vector_results, start=1):
    #     print(f"\n--- 第 {index} 个检索结果 ---")
    #     print("数据类型：", type(result))
    #     print("文本内容：", result.page_content)
    #     print("元数据：", result.metadata)
    #
    #
    # ### 9.2 测试 BM25 关键词召回
    #
    # # 使用 BM25 检索器进行关键词匹配，返回最相关的 2 个文档块。
    # # BM25 直接使用从 Redis 中读取并建立好的 BM25 索引，不需要重新解析和切分原始文件。
    # bm25_results = bm25_retrieve_documents(
    #     question=question,
    #     k=2,
    # )
    #
    # # 输出 BM25 关键词召回结果
    # print("\n========== BM25 关键词召回结果 ==========")
    #
    # for index, result in enumerate(bm25_results, start=1):
    #     print(f"\n--- 第 {index} 个检索结果 ---")
    #     print("数据类型：", type(result))
    #     print("文本内容：", result.page_content)
    #     print("元数据：", result.metadata)
