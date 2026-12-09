"""
17.1 Memory in LLM Applications
LLMs have no memory between API calls - every call starts blank.
The four main memory types each solve a different problem:

| Type           | What it stores                 | When to use                              |
|----------------|--------------------------------|------------------------------------------|
| Window memory  | Last N message turns           | Most conversational apps                 |
| Summary memory | Compressed older context       | Long conversations, cost reduction       |
| Entity memory  | Facts about named entities     | Customer service, personal assistants    |
| Vector memory  | Semantically searchable history| Research assistants, large history       |
"""

if __name__ == "__main__":
    print("17.1 Overview of LLM Memory Types: Window, Summary, Entity, Vector.")
