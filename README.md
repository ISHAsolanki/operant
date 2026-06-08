# Operant

An agentic VS Code extension — codebase RAG indexing, AI-powered multi-file editing, streaming chat, multi-agent context handoff, and pluggable LLM backends (cloud + local Ollama).

Built following the **Build Your Own Agentic IDE Extension** course.

## Quick Start

### 1. Install Node dependencies

```bash
cd operant
npm install
npm run compile
```

### 2. Set up Python sidecar

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run the extension

1. Open the `operant` folder in VS Code.
2. Press **F5** to launch the Extension Development Host.
3. Open a workspace folder (e.g. your project directory).
4. Click the Operant icon in the activity bar to focus the Chat panel.
5. Send a prompt (e.g. "Explain this codebase" or "create a stylesheet") to start interacting with the agentic indexing and code generation engine.

## Commands

| Command | Shortcut | Description |
|---------|----------|-------------|
| `Operant: Open Chat` | `Cmd+Shift+A` | Focus the chat sidebar |
| `Operant: Edit Selection` | — | Send selected code selection to the Chat sidebar |
| `Operant: Index Workspace` | — | Manually trigger indexing of the codebase |
| `Operant: Set API Key` | — | Configure API keys for Anthropic or OpenAI securely |
| `Operant: Switch Provider` | — | Switch between LLM backends (Anthropic, OpenAI, Ollama) |
| `Operant: New Session` | — | Restart the session and clear message history |

## Project Structure

```
operant/
├── src/
│   ├── extension.ts      # Main extension host entry point, command registrations, save watcher
│   ├── sidebar.ts        # WebviewViewProvider (chat panel sidebar manager and IPC router)
│   ├── sidecar.ts        # Python FastAPI sidecar process manager
│   └── edits.ts          # Structured diff generation and WorkspaceEdit handler
├── sidecar/
│   ├── main.py           # FastAPI service handling LLM execution and indexing endpoints
│   ├── indexer.py        # Tree-sitter codebase indexing and LanceDB vector store RAG
│   ├── agent.py          # Chat vs Agent plan execution and token budget handoff logic
│   └── providers.py      # LLM Provider classes (Anthropic, OpenAI, Ollama)
├── webview/
│   └── index.html        # HTML, CSS theme styles, and JavaScript UI panel code
└── package.json          # Extension manifest, commands configuration, and NPM dependencies
```

## License

MIT
