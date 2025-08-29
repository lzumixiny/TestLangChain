from dotenv import find_dotenv, load_dotenv

# prompt 模板
from langchain.prompts.chat import ChatPromptTemplate
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain_community.document_loaders import TextLoader

# dashscop 阿里提供的通用
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS

# 检索问答
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

_ = load_dotenv(find_dotenv())

# llm
llm = ChatTongyi(model="qwen-plus", temperature=0)


# 加载文档，
loader = TextLoader("docs/k8s.md", encoding="utf-8")
documents = loader.load()
text_splitter = RecursiveCharacterTextSplitter.from_language(
    language="markdown", chunk_size=200, chunk_overlap=0
)
pages = text_splitter.split_documents(documents)
print(f"文档切分成 {len(pages)} 个片段")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=10,
    length_function=len,
    add_start_index=True,
)
texts = text_splitter.create_documents([page.page_content for page in pages])

# 选择向量模型并且灌入数据库中
embeddings = DashScopeEmbeddings(
    model="text-embedding-v2",
)
vectorstore = FAISS.from_documents(texts, embeddings)
# 获取检索器，选择top-2相关的检索内容
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 2})

# 创建带有 system 消息的模板
prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """你是一个对接问题排查机器人。
               你的任务是根据下述给定的已知信息回答用户问题。
               确保你的回复完全依据下述已知信息，不要编造答案。
               请用中文回答用户问题。

               已知信息:
               {context} """,
        ),
        ("user", "{question}"),
    ]
)
# 自定义的提示词参数
chain_type_kwargs = {
    "prompt": prompt_template,
}


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# 定义QA链  LCEL
qa_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    }
    | prompt_template
    | llm
    | StrOutputParser()
    # 设置检索器
)
