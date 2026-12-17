# Coffee Guide Assistant

A command-line chatbot that answers coffee questions from a PDF guide. It is built with LangChain and runs locally with Ollama, so no API key is needed.

## How it works

1. `app.py` loads `docs/coffee_guide.pdf` and splits it into small chunks.
2. The chunks are turned into vectors with `nomic-embed-text` and kept in memory.
3. When you ask a question, the agent (`qwen3:4b-instruct`) can search the guide with its `kb_search` tool and use the results to answer.
4. The chat remembers earlier messages until you close it.

## Requirements

- Python 3.13 (the version it was tested with)
- [Ollama](https://ollama.com), installed and running

## Setup

Download the two models:

```bash
ollama pull qwen3:4b-instruct
ollama pull nomic-embed-text
```

From the project folder, create a virtual environment and install the packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate it with `.venv\Scripts\activate` instead.

## Usage

Run the app from the project folder:

```bash
python app.py
```

Type a question at the `Message:` prompt, or `q` to quit. For example:

- What is the standard espresso recipe?
- Why does my espresso taste sour?
- What is the difference between a latte and a cappuccino?

## Changing the answer style

Near the end of `app.py`, change `user_role` in `Context(user_role='child')`:

| Role | Style |
|---|---|
| `expert` | Technical and advanced |
| `student` | Simpler, with the proper terms |
| `child` | As if explaining to a 5 year old |
| anything else | No special style |

## Notes

- The guide was written for a fictional café, Harbour Bean.
- The model is small and can make mistakes, so check important details against the PDF.
