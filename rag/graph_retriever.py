### 1、导入依赖
import json
import networkx as nx
from pathlib import Path
from langchain_core.documents import Document
from functools import lru_cache
from rag.retriever import load_documents_from_redis


### 2、设置知识图谱文件路径
project_dir = Path(__file__).resolve().parent.parent
graph_file = project_dir / "knowledge" / "knowledge_graph.json"


### 3、读取本地知识图谱
def load_knowledge_graph() -> nx.MultiDiGraph:
    try:
        ## 3.1 读取 JSON 文件中的知识图谱数据
        with open(graph_file, "r", encoding="utf-8") as file:
            graph_data = json.load(file)  # json 转换成了 Python 字典（dict）格式

    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"知识图谱文件不存在：{graph_file}"
        ) from e

    except json.JSONDecodeError as e:
        raise ValueError(
            f"知识图谱 JSON 文件格式错误：{e}"
        ) from e

    except OSError as e:
        raise RuntimeError(
            f"知识图谱文件读取失败：{e}"
        ) from e

    try:
        ## 3.2 将 JSON 字典转换成 NetworkX 图对象
        graph = nx.node_link_graph(graph_data)
        # ⭐.node_link_graph()：把 graph_data 这个字典恢复成 NetworkX 图对象

    except Exception as e:
        raise RuntimeError(
            f"JSON 数据转换成 NetworkX 知识图谱失败：{e}"
        ) from e

    return graph


### 4、加载本地知识图谱和 Redis 中的 Document 文档块（调用函数）
graph = load_knowledge_graph()  # 调用上面的"读取本地知识图谱"函数

# ⭐直接从 Redis 中读取已经保存的完整 Document 文档块。
#   不再调用 load_knowledge()，避免重新解析和切分原始知识库文件。
#   @lru_cache(maxsize=1) 会缓存读取结果，避免重复读取 Redis。
@lru_cache(maxsize=1)
def get_documents() -> list[Document]:
    documents = load_documents_from_redis()

    return documents


### 5、知识图谱召回
def graph_retrieve_documents(
        question: str,
        k: int = 2,
) -> list[Document]:

    # 检查用户输入
    if not question or not question.strip():
        raise ValueError("用户问题不能为空。")

    if k <= 0:
        raise ValueError("知识图谱召回数量 k 必须大于 0。")

    try:
        ## 5.1. 从用户问题中匹配知识图谱里的实体
        matched_entities = [
            entity
            for entity in graph.nodes  # ⭐ 从 graph（NetworkX 知识图谱对象）中遍历所有节点，
            if entity in question
        ]  # ⭐从知识图谱的所有节点中，找出那些出现在用户问题里的实体名称

        # 返回的是知识图谱中，节点名称完整出现在用户问题里的实体，不只是关键数字

        ## 5.2. 获取匹配实体关联关系对应的 segment_id

        # 5.2.1 创建一个空集合，用来存放知识图谱召回到的 segment_id，并自动去重
        segment_ids = set()

        for entity in matched_entities:

            # ~~~~~~~~~
            ## 5.2.2 ⭐查询当前实体作为头实体时关联的关系边，并提取 segment_id
            for source, target, edge_data in graph.out_edges(
                entity,     # 要查询哪个节点的出边
                data=True,  # 同时获取每条边保存的属性数据
            ):
                """
                执行代码之前：知识图谱中已经有一条关系边

                    entity = "员工入职满一年"

                    graph.add_edge(
                        "员工入职满一年",
                        "带薪年假 5 天",
                        predicate="享有",
                        segment_id="公司员工管理制度.pdf_chunk_1"
                    )

                此时知识图谱中有：
                    员工入职满一年 ──享有──→ 带薪年假 5 天

                这条关系边保存的属性是：

                    {
                        "predicate": "享有",
                        "segment_id": "公司员工管理制度.pdf_chunk_1"
                    }

                执行：

                    for source, target, edge_data in graph.out_edges(
                        entity,
                        data=True,
                    ):
                        print(source)
                        print(target)
                        print(edge_data)

                得到：

                    员工入职满一年

                    带薪年假 5 天

                    {
                        'predicate': '享有',
                        'segment_id': '公司员工管理制度.pdf_chunk_1'
                    }

                """

                # ⭐graph.out_edges(节点名称, data=True)：
                # 用于查询指定节点的所有出边（以该节点为起点的关系边）
                segment_id = edge_data.get("segment_id")

                if segment_id:
                    segment_ids.add(segment_id)

            # ~~~~~~~~~
            ## 5.2.3 ⭐获取该实体作为尾实体时关联的关系

            # ⭐查询指定节点作为尾实体时的所有关系边，同时获取每条边的属性
            for source, target, edge_data in graph.in_edges(
                entity,
                data=True,
            ):

                segment_id = edge_data.get("segment_id")

                if segment_id:
                    segment_ids.add(segment_id)

            # ~~~~~~~~~

        ## 5.3 根据 segment_id 找回原始 Document 文档块
        results = []

        # ⭐从 Redis 中获取完整 Document 文档块集合。
        #   每个 Document 都包含 page_content 和 metadata。
        documents = get_documents()

        for document in documents:

            segment_id = document.metadata.get("segment_id")

            if segment_id in segment_ids:
                results.append(document)

            ## 达到指定召回数量后停止
            if len(results) >= k:
                break

        return results
        # 返回的就是知识图谱检索出来的、符合用户问题的原始 Document 对象列表

    except Exception as e:
        raise RuntimeError(
            f"知识图谱检索失败：{e}"
        ) from e
    # 返回的就是知识图谱检索出来的、符合用户问题的原始 Document 对象列表
"""
用户输入问题 question、召回数量 k
        ↓
检查 question 是否为空、k 是否大于 0
        ↓
    ┌───┴────┐
    ↓        ↓
 输入无效   输入有效
    ↓        ↓
抛出       5.1 匹配知识图谱中的实体
ValueError          ↓
          得到 matched_entities 实体列表
                    ↓
          5.2 获取匹配实体关联的关系
                    ↓
              遍历每个匹配实体
                    ↓
          ┌─────────┴─────────┐
          ↓                   ↓
      5.2.2 查询出边       5.2.3 查询入边
      当前实体作为头实体   当前实体作为尾实体
          ↓                   ↓
          └─────────┬─────────┘
                    ↓
          提取每条关系边的 segment_id
                    ↓
          存入 segment_ids 集合（自动去重）
                    ↓
          5.3 从 Redis 获取完整 Document 文档块集合
                    ↓
          根据 segment_id 找回对应的 Document
                    ↓
               得到 results 列表
                    ↓
              return results
                    ↓
             返回 List[Document]

       检索过程中发生异常
                    ↓
             捕获 Exception
                    ↓
             抛出 RuntimeError
"""




### 6、测试知识图谱召回
if __name__ == "__main__":

    # 用户提问
    question = "员工入职满一年享有几天带薪年假？"

    # 调用知识图谱召回函数
    results = graph_retrieve_documents(
        question=question,
        k=2,
    )

    # 打印召回结果数量
    print(f"知识图谱召回文档数量：{len(results)}")

    # 打印每个 Document 对象的内容和 metadata
    for index, document in enumerate(results, start=1):

        print(f"\n### 第 {index} 个 Document")

        print("文本内容：")
        print(document.page_content)

        print("metadata：")
        print(document.metadata)