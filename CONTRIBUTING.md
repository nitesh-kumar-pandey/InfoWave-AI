# Contributing to InfoWave AI

Thank you for your interest in contributing! Please follow these steps:

## How to Contribute
1. **Fork** the repository on GitHub.
2. **Clone** your fork locally:
   ```bash
   git clone [https://github.com/your-username/InfoWave-AI.git](https://github.com/your-username/InfoWave-AI.git)
   cd InfoWave-AI
   ```
3. **Create a branch** for your change:
   ```bash
   git checkout -b feature/your-feature-name
   ```
4. **Make your changes** and test locally with `streamlit run INFOWAVEAI.py`.
5. **Check syntax** before committing:
   ```bash
   python -m py_compile INFOWAVEAI.py
   ```
6. **Commit and push** your branch, then open a **Pull Request** against `master`.

## Guidelines
- Keep changes focused and well-described.
- Never commit `.env`, API keys, `venv/`, or `.faiss_cache/`.
- Update `requirements.txt` if you add any new dependency.
