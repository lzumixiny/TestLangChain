# TestLangChain

This repository provides a simple test project to experiment with [LangChain](https://www.langchain.com/) use qwen model.  
It demonstrates how to set up the environment, install dependencies, and run the project locally.

---

## 🚀 Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/lzumixiny/TestLangChain.git
cd TestLangChain
```
### 2. Create  virtual environment

```
uv sync --locked --no-install-project --no-dev
```

### 3. Configure environment variables
```
cp .env.example .env
```
Then edit .env and add your keys

### 4. Run

```python
uv run main.py
```
open frontend->index.html