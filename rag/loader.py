"""
通用文档加载模块
功能：
    1、自动读取 knowledge 目录及其子目录中的多格式文件
    2、使用 Docling 统一解析不同格式的文档
    3、将解析结果转换成 LangChain Document 对象
    4、使用 RecursiveCharacterTextSplitter 进行文本切分
    5、为每个文本块添加统一的 metadata
    6、将切分后的 Document 对象持久化保存
    7、后续直接读取保存的 Document，不重复解析和切分
"""

import json
from pathlib import Path        # Path 是 Python 标准库 pathlib 中的类，用来处理文件路径
from docling.document_converter import DocumentConverter    #导入 Docling 文档转换器
    #把 PDF、Word、PPT、HTML 等原始文件，解析并转换成下游更容易处理的统一结构（如 Markdown、JSON 或分块文本）
from langchain_core.documents import Document               #导入 Document 文档对象，用于封装Document对象
from langchain_text_splitters import RecursiveCharacterTextSplitter     #递归文本分割器，用于分割文本


### 1、定义支持的文档格式
# Docling 可以统一解析多种格式的文档(后续如果需要支持其他格式，可以在这里继续添加)
supported_extensions = {
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".txt",
    ".md",
    ".html",
}


### 2、定义文本加载和切割函数（函数最终返回切分后的list[Document]）
#⭐流程：读取知识库文件 → 使用 Docling 解析 → 转换成 Document → 按长度切分 → 添加 metadata → 返回 Document 列表
def load_knowledge():
    """读取知识库，并返回切分后的 Document 列表"""

    ## 2.1 获取加载知识库的地址（非固定写死）
    #获取当前 loader.py 所在的 rag 目录
    rag_dir = Path(__file__).resolve().parent
        #★rag_dir 保存的是一个 Path 对象，表示 rag 文件夹的路径。
    project_dir = rag_dir.parent    #找到项目根目录
        #获取 rag 文件夹的上一级目录，也就是项目根目录
    """
    __file__：      表示当前文件（loader.py）的路径。
    Path(__file__)：把文件路径转换成 Path 对象，以便操作路径。
    .resolve()：    将路径解析为绝对路径。
    .parent：       获取当前路径的上一级目录。
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    上面两行代码等价于project_dir = Path(__file__).resolve().parents[1]
    唯一差别：越界/根目录时的表现
        rag_dir.parent（链式 .parent）：到达根目录后再调 .parent 会停在根目录自身（不会报错）。
        parents[n]：索引超出父目录层数时会抛出 IndexError。        
    """
    #拼接出知识库目录的完整路径
    knowledge_dir = project_dir / "knowledge"

    ## 2.2 获取知识库目录下的所有支持格式文件（knowledge_files为待转化切分所有文档Path 路径对象）
    knowledge_files = sorted(   #⭐sorted() 默认按照元素的大小关系升序排序,返回列表格式
        file_path
        for file_path in knowledge_dir.rglob("*")   #递归查找knowledge_dir目录及其所有子目录中的内容
        if file_path.is_file()                      #⭐.is_file()判断当前路径是不是文件（True：是文件；False：不是文件（例如目录））
        and file_path.suffix.lower() in supported_extensions    #文件格式是不是上面我们定义的范围
    )   #⭐.rglob("*")：递归查找目录中的所有内容，"*"：匹配所有名称。  .suffix：获取文件的扩展名。
        #使用rglob("*") 递归查找 knowledge 目录及其子目录中的所有文件。只保留文件，并根据文件扩展名筛选支持的格式

    # 如果没有找到支持格式的文件，则提示错误
    if not knowledge_files:
        raise FileNotFoundError(
            f"知识库目录中没有找到支持格式的文件：{knowledge_dir}"
        )

    ## 2.3 定义切分结果的持久化文件路径
    #⭐定义保存切分后的 Document 保存的目录（用于BM25 关键词检索）
    chunks_file = knowledge_dir / "document_chunks.json"

    # 情况①：如果文档已经切分好了，直接封装成Document对象，存到document_chunks.json文件中~~~~~~~~~
    #⭐如果已经存在保存文件，则直接读取，不再重新解析和切分
    if chunks_file.exists():

        with open(chunks_file, "r", encoding="utf-8") as file:
            chunks_data = json.load(file)   #字典格式
            """
            此时的chunks为：
            chunks_data = [
                    {
                        "page_content": "员工享有3天婚假",
                        "metadata": {
                                    "document_id": "员工管理制度.pdf",
                                    "segment_id": "员工管理制度.pdf_chunk_1"
                                    }
                    },
                    {
                        "page_content": "员工请假需要提前申请",
                        "metadata": {
                                    "document_id": "员工管理制度.pdf",
                                    "segment_id": "员工管理制度.pdf_chunk_2"
                                    }
                    }
            ]
            """

        #⭐将 JSON 字典重新转换成 LangChain Document 对象
        chunks = [
                   Document(
                            page_content=item["page_content"],
                            metadata=item["metadata"]
                           ) for item in chunks_data
                 ]   # item遍历的是 chunks_data 列表中的每一个字典

        print(f"已从持久化文件读取 {len(chunks)} 个文本块")

        return chunks   #⭐如果已经切分好了，则就把document_chunks.json封装成Document的对象，
                        # 直接存向量数据库就可以了，此函数结束

    # 情况②：如果文档未切分(document_chunks.json不存在)~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    #先Docling转化、封装Document。再切分（切分好后保存本地），最后完善封装
    """
    多个原始文档
        ↓
    Docling 逐个解析
        ↓
    转换成 Markdown 文本
        ↓
    封装成 LangChain Document 对象
        ↓
    添加到 documents 列表
        ↓
    RecursiveCharacterTextSplitter 切分
        ↓
    生成 chunks（切分后的 Document 列表）
        ↓
    为每个文本块添加 segment_id
        ↓
    得到最终切分结果
    """

    ## 2.4 使用 Docling 逐个解析文件
    # 2.4.1 ⭐创建 Docling 文档转换器，用于解析不同格式的文件
    converter = DocumentConverter()
        # 只是创建文档转换器对象，还没有真正解析文件内容
    """
    Docling 文档解析器。
    它的核心作用：
        使用一个统一的文档转换器，
        解析 PDF、Word、PPT、Excel、TXT、Markdown 等不同格式的文件。
    ⭐⭐⭐
    基本使用方式：
        1、converter = DocumentConverter()                         #创建文档转换器对象。
        2、result = converter.convert("a.pdf")                     #真正执行文档解析。
        3、markdown_text = result.document.export_to_markdown()
                                #result.document：获取 Docling 解析后的文档对象。
                                #export_to_markdown()： 将解析结果转换成 Markdown 格式的文本。
        #最终返回的是Markdown格式的文本
    _______________________________________________________________________
    对比              LangChain Loader             Docling
    文件读取            加载器完成                   Docling 完成
    文档解析            加载器完成                   Docling 完成
    创建Document      加载器自动封装                 我们自己封装
    metadata        加载器提供基础信息source         我们自己指定
    返回结果            List[Document]             Docling 解析结果，需自行转换
    _______________________________________________________________________
    LangChain Loader：
        原始文件 → Loader → List[Document]
    
    Docling：
        原始文件 → Docling → Markdown 字符串
                                 ↓
                            自己封装 Document
                                 ↓
                            List[Document]
    """

    # 2.4.2 创建一个空列表，用于存放每个原始文件解析后生成的 Document 对象
    documents = []

    # 2.4.3 遍历知识库目录下找到的所有文件
    for file_path in knowledge_files:   #knowledge_files为待分割的所有文件Path路径对象列表

        # 将 Path 对象转换成字符串，传给 Docling 进行文件解析，返回的是 ConversionResult 对象
        result = converter.convert(str(file_path))
            #⭐Docling文档转换器.convert()：真正执行文档解析，传入文档路径，返回 ConversionResult 对象

        # 将解析结果转换成 Markdown 文本
        markdown_text = result.document.export_to_markdown()
            #⭐.document：获取ConversionResult对象的 document 属性，得到 Docling 解析后的文档对象
            #⭐.export_to_markdown()：将解析结果转换成 Markdown 格式的文本

        # 2.4.4 获取当前文件相对于知识库目录的路径（返回的是仍是Path对象）
        relative_path = file_path.relative_to(knowledge_dir)
            #⭐file_path.relative_to(other_path)：计算一个路径相对于另一个路径的相对路径
        """
        假设：
            knowledge_dir = Path("D:/AI项目/p02/knowledge")
            file_path = Path("D:/AI项目/p02/knowledge/公司制度/员工管理制度.pdf")
        执行：file_path.relative_to(knowledge_dir)
        返回：Path("公司制度/员工管理制度.pdf")
        """

        # 2.4.5 将相对路径转换为字符串，统一使用 / 作为路径分隔符，作为文档标识
        document_id = relative_path.as_posix()      #Path对象转为str
            #relative_path：相对路径对象（Path 对象）
            #⭐.as_posix()：将 Path 对象转换为字符串（str），并统一使用 / 作为路径分隔符
        """
        relative_path = Path("公司制度/员工管理制度.pdf")
        执行document_id = relative_path.as_posix()后，返回
        document_id = "公司制度/员工管理制度.pdf"
        """

        # 2.4.6 ⭐将解析后的 Markdown文本封装成LangChain Document对象
        document = Document(
            page_content=markdown_text,              #经过Docling解析出来的文本
            metadata={
                "source": str(file_path.resolve()),  #保存原文件的绝对路径（字符串）
                "document_id": document_id           #⭐保存原文件的相对路径（字符串），作为文档唯一标识
                }
        )

        # 2.4.7将当前文件对应的 Document 对象添加到 documents 列表
        documents.append(document)
            #⭐返回的是 List[Document]，每个原始文件解析后封装成一个 Document 对象，
            #⭐每个 Document 对象都有自己的 document_id，用于标识对应的原始文件。
        """
        遍历逐渐往documents列表中添加封装好的Document对象
        documents = [
                     Document(
                         page_content="# 公司介绍\n这是一家人工智能技术公司。",
                         metadata={
                                    "source": r"D:\AI项目\p02\knowledge\公司介绍.pdf",
                                    "document_id": "公司介绍.pdf"
                                   }
                     ),
                     Document(
                         page_content="# 产品介绍\n公司主要开发智能客服系统。",
                         metadata={
                                    "source": r"D:\AI项目\p02\knowledge\产品介绍.docx",
                                    "document_id": "产品介绍.docx"
                                   }
                     ),
                     ……
                 ]
        现在还未切分，列表里面的每一个Document对象都是一个单独的文件
        """

    print(f"成功解析 {len(documents)} 个文档")

    #切分~~~~~~
    #切分完之后，需要向Document对象的metadata添加一个键对，以区分同一文档的不同片段

    ## 2.5 使用 LangChain 文本切分器进行长度控制
    # 2.5.1 创建递归字符文本切分器
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,       # 每个文本块的目标长度
        chunk_overlap=80,     # 相邻文本块保留 80 个字符的重叠
        length_function=len,  # 使用 Python 的 len() 计算文本长度
        separators=[
            "\n\n",           #优先按照两个换行符切分
            "\n",             #其次按照一个换行符切分
            "。",
            "！",
            "？",
            "；",
            "，",
            " ",
            ""
        ]
    )

    # 2.5.2 将原始 Document 列表切分成更小的 Document 列表
    # 此步骤会把每一个上传的文件形成的Document对象，都切成更细的Document对象
    chunks = text_splitter.split_documents(documents)
        #⭐文本分割器.split_documents(待分隔的list[Document])：执行文本切分
    """
    切分的时候会保留原Document对象的metadata，如下：
        chunks = [
                  Document(
                      page_content="公司介绍的第一部分文本……",
                      metadata={
                                "source": r"D:\AI项目\p02\knowledge\公司介绍.pdf",
                                "document_id": "公司介绍.pdf"
                               }
                  ),
                  Document(
                      page_content="公司介绍的第二部分文本……",
                      metadata={
                                "source": r"D:\AI项目\p02\knowledge\公司介绍.pdf",
                                "document_id": "公司介绍.pdf"
                               }
                  ),
                  Document(
                      page_content="公司介绍的第三部分文本……",
                      metadata={
                                "source": r"D:\AI项目\p02\knowledge\公司介绍.pdf",
                                "document_id": "公司介绍.pdf"
                               }
                  ),
                  ……
              ]
    同一个文件的被切分的片段的metadate都是相同的，下面我们要增加一个键值对segment_id，来区分同一个文档的不同片段
    """

    ## 2.6 完善Document：为每个 Document 添加的metadata字典添加 segment_id键值对（区分同一文件切分的不同片段）
    # 创建一个空字典，用于分别统计每个原始文件生成了多少个文本块
    document_chunk_counts = {}

    # 遍历切分后的所有 Document 文本块
    for document in chunks:

        #2.6.1 获取当前文本块所属的原始文件 document_id
        document_id = document.metadata["document_id"]

        # 2.6.2获取当前文件已经统计的文本块数量
        # 如果字典中还没有当前 document_id，则默认从 0 开始
        # 然后加 1，并将结果保存回字典
        document_chunk_counts[document_id] = (
            document_chunk_counts.get(document_id, 0) + 1
        )
        """
        document_chunk_counts = {
                                 "员工管理制度.pdf": 3,   #表示该文件被切割成几个部分
                                 "公司考勤制度.pdf": 2
                                }
        """

        # 2.6.3获取当前文件对应的文本块序号
        # 注意：chunk_index 只是临时变量，不会保存到 metadata 中
        chunk_index = document_chunk_counts[document_id]

        # 2.6.4 ⭐添加文本块唯一标识（也就是给metadata字典添加一对键值对segment_id）
        document.metadata["segment_id"] = (
            f"{document_id}_chunk_{chunk_index}"
        )   # 完善Document对象，这样每一个Document对象可以通过document_id来区分是由哪个文件来的，
            # 通过segment_id区分哪一个文件的哪一个部分

    ## 2.7 返回最终切分后的 Document 列表
    print(f"文档切分完成，共生成 {len(chunks)} 个文本块")
    """
    此时返回的是：
    chunks = [
              Document(
                  page_content="公司介绍的第一部分文本……",
                  metadata={
                      "source": r"D:\AI项目\p02\knowledge\公司介绍.pdf",
                      "document_id": "公司介绍.pdf",
                      "segment_id": "公司介绍.pdf_chunk_1"
                  }
              ),
              Document(
                  page_content="公司介绍的第二部分文本……",
                  metadata={
                      "source": r"D:\AI项目\p02\knowledge\公司介绍.pdf",
                      "document_id": "公司介绍.pdf",
                      "segment_id": "公司介绍.pdf_chunk_2"
                  }
              ),
              ……
          ]
    """


#将切分好的内容保存为Json文件，保存到document_chunks.json文件中，供BM25检索使用~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    """
    本质：保存时转换成 JSON，读取时恢复成 Document 对象。
        Document 对象
            ↓
        提取 page_content 和 metadata
            ↓
        转换成 Python 字典
            ↓
        json.dump()
            ↓
        保存为 document_chunks.json
            ↓
        下次 json.load() 读取
            ↓
        字典重新封装成 Document 对象
    """
    ## 2.8 将切分后的 Document 对象保存为 JSON 文件
    #⭐Document 对象不能直接通过 json.dump() 保存，需要先转换成字典
    chunks_data = [
        {
            "page_content": document.page_content,
            "metadata": document.metadata
        }
        for document in chunks
    ]

    #⭐将所有 Document 文档块写入 JSON 文件，保存文本内容和 metadata
    with open(chunks_file, "w", encoding="utf-8") as file:
        json.dump(chunks_data, file, ensure_ascii=False, indent=4)

    print(f"已将 {len(chunks)} 个文本块保存到：{chunks_file}")

    return chunks
"""
  load_knowledge()
        ↓
定位 knowledge 知识库目录
        ↓
获取目录下所有支持格式的原始文档
        ↓
检查 document_chunks.json 是否存在
        ↓
       判断
      ↙     ↘
   存在       不存在
    ↓           ↓
读取 JSON    创建 Docling 转换器
    ↓           ↓
json.load()  逐个解析原始文档
    ↓           ↓
得到字典列表  转换成 Markdown 文本
    ↓           ↓
遍历每个字典  封装成 Document 对象
    ↓           ↓
重新封装成    添加到 documents 列表
Document 对象      ↓
    ↓          使用文本切分器
    ↓          切分所有 Document
    ↓               ↓
    ↓          生成 chunks 列表
    ↓               ↓
    ↓          为每个文本块添加 segment_id(完善封装)
    ↓               ↓
    ↓          转换成 Python 字典
    ↓               ↓
    ↓          保存为 document_chunks.json
    ↓               ↓
    └───────┬───────┘
            ↓
      得到 chunks
      （List[Document]）
            ↓
         return
            ↓
          返回
"""






### 3、测试文本加载和切分结果
if __name__ == "__main__":

    # 调用函数，加载知识库并完成文本切分
    chunks = load_knowledge()

    print(f"\n知识库共加载并切分为 {len(chunks)} 个文本块\n")

    # 遍历并查看每个文本块
    for document in chunks:

        print("=" * 80)

        # 输出原始文件的标识
        print(f"文档 ID：{document.metadata.get('document_id')}")

        # 输出文本块的唯一标识
        print(f"文本块唯一 ID：{document.metadata.get('segment_id')}")

        # 输出原始文件的绝对路径
        print(f"来源文件：{document.metadata.get('source')}")

        # 输出当前文本块的字符长度
        print(f"文本长度：{len(document.page_content)}")

        print("文本内容：")

        print(document.page_content)

        print()