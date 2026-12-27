"""
build_knowledge_graph(llm)  #本文件的主函数(最后一个函数)
        │
        ├── graph.clear()
        │
        ├── load_documents_from_redis()
        │       ↓
        │   从 Redis 获取已经保存的 Document 文档块列表
        │
        ├── 遍历每一个 Document
        │       │
        │       ├── extract_knowledge_triples()
        │       │       │
        │       │       ├── KnowledgeGraphExtraction
        │       │       │
        │       │       └── KnowledgeTriple
        │       │
        │       │       ↓
        │       │   返回三元组列表
        │       │
        │       └── add_triples_to_graph()
        │               ↓
        │           添加实体节点和关系边
        │
        ├── save_knowledge_graph()
        │       ↓
        │   保存 JSON 文件
        │
        └── return graph

~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
函数          作用         输入     返回结果
save_knowledge_graph()  将 NetworkX 知识图谱保存为 JSON 文件 graph 知识图谱对象   None
extract_knowledge_triples() 调用 LLM，从 Document 文档块中自动抽取知识三元组    document、llm   List[KnowledgeTriple]
add_triples_to_graph()  将抽取出来的三元组添加到 NetworkX 知识图谱，创建实体节点和关系边  graph、triples、document None
build_knowledge_graph() 组织整个构建流程，从 Redis 加载文档、抽取三元组、构建图谱、保存 JSON   llm    nx.MultiDiGraph
"""

### 1、导入依赖
import networkx as nx    # NetworkX：用于创建、管理和查询知识图谱
import json              # JSON：用于将知识图谱保存到本地 JSON 文件

from pathlib import Path    # Path：用于处理文件路径
from langchain_core.documents import Document
from rag.retriever import load_documents_from_redis   # 从 Redis 加载已经保存的知识库文档
from pydantic import BaseModel, Field


### 2、初始化知识图谱
graph = nx.MultiDiGraph()   #nx是NetworkX 的别名，由上面导入
    #⭐.MultiDiGraph()：创建一个 NetworkX 有向多重图对象，用于存储知识图谱中的实体（节点）和关系（边）。
"""
# 创建有向多重图，用于存储知识图谱中的实体和关系
# 有向：表示关系具有方向，例如 A 公司 -> 全资子公司 -> 央视网
# 多重图：允许两个实体之间存在多种不同的关系

NetworkX 是 Python 的一个图数据结构和图算法库。
它可以帮我们创建和操作知识图谱。

MultiDiGraph()
这是 NetworkX 提供的一个图类型。
拆成两个概念：
    - DiGraph：有向图，关系具有方向。
    - MultiGraph：多重图，两个节点之间允许存在多条关系。
MultiDiGraph 把两者结合起来。
"""


## 2.1、设置知识图谱保存路径
project_dir = Path(__file__).resolve().parent.parent
    #获取当前文件所在目录的上上一级目录，也就是项目根目录
graph_file = project_dir / "knowledge" / "knowledge_graph.json"
    #设置知识图谱 JSON 文件的保存路径


#--------------------------------------------------------
"""
两个类：
——————————————————————————————————————————————————————————————————————————————————————————————————————————————————
类                               作用
KnowledgeTriple             定义一条知识三元组的数据结构，包含三个字段：subject（头实体）、predicate（关系）、object（尾实体）。
KnowledgeGraphExtraction    定义 LLM 整体抽取结果的数据结构，通过 triples 属性保存多条 KnowledgeTriple 对
——————————————————————————————————————————————————————————————————————————————————————————————————————————————————
四个函数：
——————————————————————————————————————————————————————————————————————————————————————————————————————————————————
函数                              作用
save_knowledge_graph()      将 NetworkX 知识图谱对象转换成 Python 字典，再保存为 JSON 文件。
extract_knowledge_triples() 调用 LLM，从 Document 文档块中自动抽取知识三元组，返回三元组列表。
add_triples_to_graph()      将知识三元组添加到 NetworkX 知识图谱中，创建实体节点和关系边，并记录关系来源。
build_knowledge_graph()     组织整个知识图谱构建流程：从 Redis 加载文档 → LLM 抽取三元组 → 添加节点和关系边 → 保存 JSON → 返回知识图谱。
——————————————————————————————————————————————————————————————————————————————————————————————————————————————————

- KnowledgeTriple、KnowledgeGraphExtraction：定义数据结构，供 LLM 结构化输出使用。
- save_knowledge_graph()、extract_knowledge_triples()、add_triples_to_graph()：定义功能函数，供最后的构建流程调用。
"""
#⭐下面的几个类和函数：都是供最后面的主函数build_knowledge_graph调用


### 3、保存知识图谱
def save_knowledge_graph(graph: nx.MultiDiGraph) -> None:
    """
    将 NetworkX 知识图谱保存为 JSON 文件。
    参数：
        graph：已经构建好的 NetworkX 有向多重图。
    返回：
        None：只负责保存文件，不返回数据。
    """

    # 将 NetworkX 图对象转换成可以序列化为 JSON 的字典
    graph_data = nx.node_link_data(graph)   #graph：前面定义的NetworkX 的有向多重图对象
        #⭐.node_link_data()：把图对象转换成普通 Python 字典

    # 创建知识图谱 JSON 文件所在的目录
    #★上面的graph_file只是定义了 JSON 文件路径，本步才创建 JSON 文件所在的文件夹
    graph_file.parent.mkdir(parents=True, exist_ok=True)
        #⭐.parent ：用于获取当前路径的上一级目录
        #⭐.mkdir()：是 Path 对象的方法，用于创建文件夹

    # 将知识图谱数据写入 JSON 文件
    with open(graph_file, "w", encoding="utf-8") as file:

        # ensure_ascii=False：保存中文时不转换成 Unicode 编码
        # indent=4：设置 JSON 缩进为 4 个空格，方便查看
        json.dump(
            graph_data,
            file,
            ensure_ascii=False,
            indent=4,
        )   #将 Python 字典 graph_data 转换成 JSON 格式，并写入已经打开的文件 file 中

    print(f"知识图谱保存成功：{graph_file}")


### 4、定义知识图谱三元组的数据结构
class KnowledgeTriple(BaseModel):
    """
    定义一条知识三元组。

    subject：头实体
    predicate：关系
    object：尾实体
    """
    subject: str = Field(description="知识关系中的头实体")         # 头实体
    predicate: str = Field(description="头实体与尾实体之间的关系")  # 实体之间的关系
    object: str = Field(description="知识关系中的尾实体")          # 尾实体


### 5、定义 LLM 的整体抽取结果
class KnowledgeGraphExtraction(BaseModel):
    """
    定义 LLM 从一段文本中抽取出来的全部三元组。
    """
    # 保存多条知识三元组
    triples: list[KnowledgeTriple] = Field(
        default_factory=list,
        description="从文本中抽取出来的所有知识三元组",
    )


### 6、定义 LLM 自动抽取知识三元组的函数
def extract_knowledge_triples(
        document: Document,     #从Redis抽出的封装的Document对象
        llm,                    #大模型
    ) -> list[KnowledgeTriple]:
    """
    使用 LLM 从 Document 文档块中自动抽取知识三元组。
    参数：
        document：需要抽取知识的 LangChain Document 对象。
        llm：已经初始化好的聊天大模型。
    返回：
        list[KnowledgeTriple]：抽取出来的知识三元组列表。
    """

    ## 6.1 将 LLM 的输出格式约束为 KnowledgeGraphExtraction（三元组）
    structured_llm = llm.with_structured_output(
        KnowledgeGraphExtraction
    )

    ## 6.2 设置知识抽取系统提示词
    prompt = f"""
             你是一个知识图谱构建助手。

             请从下面的文本中抽取实体之间的关系，并转换成知识三元组。

             抽取要求：
             1. subject：关系中的头实体。
             2. predicate：头实体与尾实体之间的关系。
             3. object：关系中的尾实体。
             4. 只抽取原文明确表达的事实，不要编造信息。
             5. 如果文本中没有明确的实体关系，返回空列表。
             6. 尽可能保留实体的完整名称。

             需要抽取的文本：

             {document.page_content}
             """

    ## 6.3 调用 LLM，执行知识三元组抽取
    result = structured_llm.invoke(prompt)
        #返回的是KnowledgeGraphExtraction 对象
    """
    返回的是对象：
    KnowledgeGraphExtraction(
                            triples=[
                                KnowledgeTriple(
                                            subject="员工入职满一年",
                                            predicate="享有",
                                            object="带薪年假 5 天"
                                        ),
                                KnowledgeTriple(
                                            subject="员工入职满三年",
                                            predicate="享有",
                                            object="年假 10 天"
                                        ),
                                KnowledgeTriple(
                                            subject="员工入职满十年",
                                            predicate="享有",
                                            object="年假 15 天"
                                        )
                            ]
                        )
    """

    ## 6.4 返回从对象抽取出来的三元组列表
    return result.triples
    """
    返回：
        [
            KnowledgeTriple(
                        subject="员工入职满一年",
                        predicate="享有",
                        object="带薪年假 5 天"
                    ),
            KnowledgeTriple(
                        subject="员工入职满三年",
                        predicate="享有",
                        object="年假 10 天"
                    ),
            KnowledgeTriple(
                        subject="员工入职满十年",
                        predicate="享有",
                        object="年假 15 天"
                    )
        ]
    """


### 7、将知识三元组添加到知识图谱
def add_triples_to_graph(
        graph: nx.MultiDiGraph,             #NetworkX 知识图谱对象
        triples: list[KnowledgeTriple],     #抽取出来的知识三元组列表
        document: Document,                 #这些三元组对应的原始 Document 文档块
    ) -> None:
    """
    将知识三元组添加到 NetworkX 知识图谱中。
    参数：
        graph：NetworkX 知识图谱对象。
        triples：上一步extract_knowledge_triples函数抽取出来的三元组列表
        document：这些三元组对应的原始 Document 文档块。
    返回：
        None：只负责将节点和关系添加到图谱中。
    """

    ## 7.1 获取当前 Document 文档块的 metadata元数据（附属信息）
    metadata = document.metadata

    ## 7.2 获取文档来源、文档 ID 和文本块 ID
    source = metadata.get("source")
    document_id = metadata.get("document_id")
    segment_id = metadata.get("segment_id")

    ## 7.3 遍历 LLM 抽取出来的每一条知识三元组
    for triple in triples:  #依次取出 triples 列表中的每一个 KnowledgeTriple(…) 对象

        ## 7.4 将头实体添加为知识图谱节点
        graph.add_node(
            triple.subject,        # 获取当前 KnowledgeTriple 对象的 subject 属性值，作为要添加的节点名称（头实体）
            entity_type="entity",  # 给刚添加的节点添加一个自定义属性：属性名为 entity_type，属性值为 "entity"
        )
        """
        triple为上面的函数提取出来的三元组列表：
           [
            KnowledgeTriple(
                        subject="员工入职满一年",
                        predicate="享有",
                        object="带薪年假 5 天"
                    ),
            KnowledgeTriple(
                        subject="员工入职满三年",
                        predicate="享有",
                        object="年假 10 天"
                    ),
            KnowledgeTriple(
                        subject="员工入职满十年",
                        predicate="享有",
                        object="年假 15 天"
                    )
        ]
        ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
        例如，第一次循环时：
            triple.subject = "员工入职满一年"
            执行 graph.add_node() 后，相当于在知识图谱中添加一个名称为
            "员工入职满一年" 的节点，并给这个节点添加以下自定义属性：
            {
                "entity_type": "entity"
            }

            其中：
                "entity_type"：自己命名的节点属性名称。
                "entity"：自己设置的节点属性值，表示该节点属于实体类型。
        """

        ## 7.5 将尾实体添加为知识图谱节点
        graph.add_node(
            triple.object,          #关系边的终点（尾实体）,### 4中定义的
            entity_type="entity",
        )
        #⭐⭐.add_node(节点名称, 属性名=属性值) ：是 NetworkX 添加节点的基本用法

        ## 7.6 将两个实体之间的关系添加为知识图谱边
        graph.add_edge(
            triple.subject,
            triple.object,      #⭐前两个参数：确定连接哪两个节点（起点节点、终点节点）
            predicate=triple.predicate, #两个实体之间的关系
            source=source,              #原始文件路径
            document_id=document_id,    #原始文档标识
            segment_id=segment_id,      #产生这条关系的文本块标识
        )


#--------------------------------------------------------


### 8、构建完整知识图谱
def build_knowledge_graph(llm) -> nx.MultiDiGraph:
    """
    加载知识库文档，使用 LLM 抽取知识三元组，并构建知识图谱。
    参数：
        llm：已经初始化好的聊天大模型。
    返回：
        nx.MultiDiGraph：构建完成的 NetworkX 知识图谱。
    """

    ## 8.1 清空之前的知识图谱，避免重复构建时残留旧数据
    graph.clear()   #.clear()：清理知识图谱

    ## 8.2 从 Redis 加载已经保存的知识库文档块
    documents = load_documents_from_redis()

    ## 8.3 遍历每一个 Document 文档块
    for document in documents:

        ## 8.4 调用函数：使用 LLM 从当前文档块中抽取知识三元组
        triples = extract_knowledge_triples(
            document=document,
            llm=llm,
        )

        ## 8.5 调用上面定义的函数：将抽取出来的知识三元组添加到知识图谱
        add_triples_to_graph(
            graph=graph,
            triples=triples,
            document=document,
        )

    ## 8.6 调用上面的函数保存知识图谱：将构建完成的知识图谱保存到 JSON 文件
    save_knowledge_graph(graph)

    ## 返回构建完成的知识图谱
    return graph



### 9、运行知识图谱构建流程
if __name__ == "__main__":
    # 如果知识图谱 JSON 文件不存在，先创建空文件
    if not graph_file.exists():
        save_knowledge_graph(graph)

    # 导入 generator.py 中初始化的聊天模型
    from rag.generator import llm

    # 调用知识图谱构建函数，传入聊天模型
    knowledge_graph = build_knowledge_graph(llm)

    # 输出知识图谱节点数量
    print(f"知识图谱节点数量：{knowledge_graph.number_of_nodes()}")

    # 输出知识图谱关系数量
    print(f"知识图谱关系数量：{knowledge_graph.number_of_edges()}")