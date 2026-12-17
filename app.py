# --- Imports and environment ---
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver


# --- Local Ollama models ---
model = init_chat_model("qwen3:4b-instruct", model_provider="ollama")

embeddings = OllamaEmbeddings(model="nomic-embed-text")


# --- Knowledge base: facts the agent can search ---
loader = PyPDFLoader("docs/coffee_guide.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(docs)


# --- Context: who is asking ---
class Context(BaseModel):
    user_role: str


# --- Prompts: change the answer style by role ---
BASE_PROMPT = (
    'You are a coffee expert assistant. The knowledge base contains facts about making espresso. '
    'For any question about coffee or espresso, you must call the kb_search tool first, '
    'then answer only from its results.'
)


@dynamic_prompt
def user_role_prompt(request: ModelRequest[Context]) -> str:
    user_role = request.runtime.context.user_role

    if user_role == 'expert':
        style = 'Provide technical and advanced responses.'
    elif user_role == 'student':
        style = 'Make the answer a bit simpler but use the proper terms.'
    elif user_role == 'child':
        style = 'Explain everything as if you were talking to a 5 year old.'
    else:
        style = ''

    return f'{BASE_PROMPT} {style}'


# --- Vector store and search tool ---
vector_store = InMemoryVectorStore.from_documents(chunks, embedding=embeddings)
retriever = vector_store.as_retriever(search_kwargs={'k': 5})

@tool
def kb_search(query: str) -> str:
    """Search the Harbour Bean coffee guide for information about coffee history, beans,
    roasting, grinding, brewing, espresso, milk drinks, troubleshooting and caffeine."""
    results = retriever.invoke(query)
    return "\n\n".join(f"[Page {f.metadata['page'] + 1}] {f.page_content}" for f in results)


# --- Agent ---
agent = create_agent(
    model=model,
    tools=[kb_search],
    middleware= [user_role_prompt],
    context_schema=Context,
    checkpointer=InMemorySaver(),
)


# --- Ask a question and print the answer ---

config = {"configurable": {"thread_id": "chat-1"}}

while True:
    question = input('Message: ')

    if question == 'q':
        break
    messages = [{'role': 'user', 'content': question}]

    result = agent.invoke({'messages': messages}, context=Context(user_role='child'), config=config)
    print(result['messages'][-1].content)
