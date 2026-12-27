
"""
RAGAS 评估模块

主要职责：
    1. 读取 qa_test.csv 测试问题和标准答案。
    2. 调用 P02 的三路召回、融合和重排流程，获取检索上下文。
    3. 调用 P02 原有 LLM 生成答案。
    4. 使用 RAGAS 计算四项评估指标。
    5. 将评估结果保存到 evaluation_results.csv。
————————————————————————————————————————
    - Faithfulness：答案忠实度
    - ResponseRelevancy：答案相关性
    - Context Precision：上下文精确率
    - Context Recall：上下文召回率
"""


### 1、导入依赖

import pandas as pd

from pathlib import Path

from ragas import EvaluationDataset, evaluate

from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

from ragas.metrics import (
    Faithfulness,
    ResponseRelevancy,
    LLMContextPrecisionWithReference,
    LLMContextRecall
)

# 导入 P02 原有模块
from rag.generator import generate_answer, llm
from rag.embedding import embeddings
from rag.fusion import fusion_retrieve_documents
from rag.reranker import rerank_documents


### 2、配置文件路径

# 获取当前文件所在目录
BASE_DIR = Path(__file__).resolve().parent

# 测试集路径
QA_TEST_PATH = BASE_DIR / "qa_test.csv"

# 评估结果保存路径
RESULT_PATH = BASE_DIR / "evaluation_results.csv"


### 3、初始化 RAGAS 评估模型

# ⭐ 复用 P02 原有 LLM
# LangchainLLMWrapper：将 LangChain 的 LLM 封装成 RAGAS 能使用的模型
evaluator_llm = LangchainLLMWrapper(llm)

# ⭐ 复用 P02 原有 Embedding 模型
# LangchainEmbeddingsWrapper：将 LangChain 的 Embedding 封装成 RAGAS 能使用的模型
evaluator_embeddings = LangchainEmbeddingsWrapper(embeddings)


### 4、读取测试集

def load_test_data():
    """
    读取 qa_test.csv 中的测试问题和标准答案。
    """

    # 读取 CSV 文件
    df = pd.read_csv(QA_TEST_PATH)

    # 检查 CSV 是否包含必要字段
    required_columns = {"question", "ground_truth"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "qa_test.csv 必须包含 question 和 ground_truth 两个字段。"
        )

    # 删除问题或标准答案为空的数据
    df = df.dropna(subset=["question", "ground_truth"])

    # 去除首尾空格
    df["question"] = df["question"].astype(str).str.strip()
    df["ground_truth"] = df["ground_truth"].astype(str).str.strip()

    # 删除空字符串
    df = df[
        (df["question"] != "") &
        (df["ground_truth"] != "")
    ]

    if df.empty:
        raise ValueError("qa_test.csv 中没有有效的测试数据。")

    return df


### 5、收集 RAG 问答数据

def collect_evaluation_data(df):
    """
    对测试集中的每个问题执行 RAG 问答，
    收集 RAGAS 需要的四项数据：

        user_input：用户问题
        retrieved_contexts：检索到的上下文
        response：RAG 生成的答案
        reference：标准答案
    """

    evaluation_data = []

    for index, row in df.iterrows():

        # 获取测试问题和标准答案
        question = row["question"]
        ground_truth = row["ground_truth"]

        print("\n" + "=" * 50)
        print(f"正在评估第 {index + 1} 个问题：{question}")

        # ⭐ 5.1 调用三路召回和融合去重
        documents = fusion_retrieve_documents(
            question,
            k=2
        )

        if not documents:
            print("检索结果为空，跳过该问题。")
            continue

        # ⭐ 5.2 调用 Reranker 重排
        reranked_documents = rerank_documents(
            question,
            documents,
            top_n=3
        )

        if not reranked_documents:
            print("重排结果为空，跳过该问题。")
            continue

        # ⭐ 5.3 提取 Document 对象中的文本作为检索上下文
        contexts = [
            document.page_content
            for document in reranked_documents
        ]

        # ⭐ 5.4 调用 P02 原有答案生成函数
        answer = generate_answer(question)

        # ⭐ 5.5 整理成 RAGAS 所需的数据格式
        evaluation_data.append({
            "user_input": question,
            "retrieved_contexts": contexts,
            "response": answer,
            "reference": ground_truth
        })

        print("答案生成成功！")
        print("检索上下文数量：", len(contexts))
        print("生成答案：", answer)

    return evaluation_data


### 6、执行 RAGAS 评估

def run_evaluation():

    # 读取测试集
    test_df = load_test_data()

    print(f"共读取 {len(test_df)} 条测试数据。")

    # 收集 RAG 问答数据
    evaluation_data = collect_evaluation_data(test_df)

    if not evaluation_data:
        raise ValueError("没有成功收集到可用于评估的数据。")

    # ⭐ 将普通 Python 列表转换为 RAGAS 评估数据集
    evaluation_dataset = EvaluationDataset.from_list(
        evaluation_data
    )

    # ⭐ 定义四项评估指标
    metrics = [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall()
    ]

    # ⭐ 执行 RAGAS 评估
    results = evaluate(
        dataset=evaluation_dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings
    )

    # 将评估结果转换为 Pandas DataFrame
    results_df = results.to_pandas()

    # 保存评估结果
    results_df.to_csv(
        RESULT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    # 打印评估结果
    print("\n" + "=" * 50)
    print("RAGAS 评估完成！")
    print(results_df)

    print(f"\n评估结果保存位置：{RESULT_PATH}")


### 7、程序入口

if __name__ == "__main__":
    run_evaluation()
