
### 1、导入依赖
from langchain_core.documents import Document
from rag.retriever import retrieve_documents, bm25_retrieve_documents
from rag.graph_retriever import graph_retrieve_documents


### 2、三路召回融合去重函数
def fusion_retrieve_documents(
        question: str,
        k: int = 2,     #该参数传给三路召回，确定每一路召回的Document对象的个数。
) -> list[Document]:

    # ⭐检查用户输入
    if not question or not question.strip():
        raise ValueError("用户问题不能为空。")

    if k <= 0:
        raise ValueError("每一路召回数量 k 必须大于 0。")

    ## 2.1、分别执行三路召回

    # ⭐新增：创建三个空列表，分别保存三路召回结果。
    #   如果某一路召回失败，就保留空列表，不影响其他召回方式执行。
    vector_results = []
    bm25_results = []
    graph_results = []

    # ⭐新增：记录三路召回中发生的异常。
    errors = []

    # ⭐新增：记录成功执行的召回路数。
    #   注意：成功但没有召回到文档，也算执行成功。
    success_count = 0

    # Redis 向量召回
    try:
        vector_results = retrieve_documents(
            question=question,
            k=k,
        )
        success_count += 1

    except Exception as e:
        errors.append(f"Redis 向量召回失败：{e}")

    # BM25 关键词召回
    try:
        bm25_results = bm25_retrieve_documents(
            question=question,
            k=k,
        )   #前两路召回都在retriever.py文件中
        success_count += 1

    except Exception as e:
        errors.append(f"BM25 关键词召回失败：{e}")

    # NetworkX 知识图谱召回
    try:
        graph_results = graph_retrieve_documents(
            question=question,
            k=k,
        )   #在graph_retriever.py文件中召回
        success_count += 1

    except Exception as e:
        errors.append(f"知识图谱召回失败：{e}")

    # ⭐新增：如果三路召回全部执行失败，则抛出异常。
    #   如果至少有一路执行成功，就允许使用成功路数的召回结果继续融合。
    if success_count == 0:
        raise RuntimeError(
            "三路召回全部失败：" + "；".join(errors)
        )

    # ⭐新增：打印单路召回失败信息，方便定位问题。
    for error in errors:
        print(error)

    # 2.1.1 分别检查三路召回的 metadata
    print("\n========== Redis 向量召回 ==========")
    for document in vector_results:
        print(document.metadata)

    print("\n========== BM25 关键词召回 ==========")
    for document in bm25_results:
        print(document.metadata)

    print("\n========== 知识图谱召回 ==========")
    for document in graph_results:
        print(document.metadata)


    ## 2.2、合并三路召回结果
    all_documents = (
        vector_results
        + bm25_results
        + graph_results
    )       #正常是6个Document对象，但可能有重复的，后面需要去重。


    ## 2.3、根据 segment_id 融合去重

    results = []    #创建一个空列表
    # 创建一个空集合，用来记录已经出现过的 segment_id
    seen_segment_ids = set()

    for document in all_documents:

        # 获取当前 Document 对象的 metadata属性字典中的segment_id字段
        segment_id = document.metadata.get("segment_id")

        # 如果 segment_id 已经出现过，说明是重复文档块
        if segment_id and segment_id in seen_segment_ids:
            continue

        # 将当前 Document 添加到最终结果列表
        results.append(document)

        # 记录当前 segment_id，避免后续重复添加
        if segment_id:
            seen_segment_ids.add(segment_id)

    ### 2.4、返回融合去重后的 Document 列表
    return results
"""
用户问题
   ↓
检查 question 和 k 是否有效
   ↓
分别执行三路召回
   ↓
┌──────────────┬──────────────┬──────────────┐
↓              ↓              ↓
Redis 向量召回  BM25 关键词召回  知识图谱召回
↓              ↓              ↓
└──────────────┴──────────────┘
   ↓
检查各路召回执行情况
   ↓
┌──────────────────┴──────────────────┐
↓                                     ↓
三路全部失败                         至少一路成功
↓                                     ↓
抛出 RuntimeError                    合并成功路数的召回结果
                                         ↓
                                    融合去重
                                         ↓
                                    return results
                                         ↓
                                  返回 List[Document]

注意：
单路召回失败，不影响其他路继续执行。
某一路成功但没有召回结果，不属于异常。
"""

#召⭐回解决的是「有没有找到相关知识」，Rerank 解决的是「找到的知识中，哪些最值得交给 LLM。」


### 3、测试三路召回融合
if __name__ == "__main__":

    # 用户提问
    question = "工作3年有多少年假"

    # 调用三路召回融合函数
    results = fusion_retrieve_documents(
        question=question,
        k=2,
    )

    # 打印融合后的文档数量
    print(f"三路融合去重后的文档数量：{len(results)}")

    # 打印每个 Document 的内容和 metadata
    for index, document in enumerate(results, start=1):
        print(f"\n### 第 {index} 个 Document")
        print("文本内容：")
        print(document.page_content)
        print("metadata：")
        print(document.metadata)
