# Changelog

All notable changes to the "operant" extension will be documented in this file.

## [0.2.0]

- Swapped file saving and diff-tab closing order to automatically save modified documents cleanly without triggering dirty editor prompts.
- Introduced strict LLM prompt guidelines to enforce proper relative filenames (e.g. `style.css`, `index.html`) and prevent default editor placeholder names (like `Untitled-1.css`, `<!DOCTYPE html>.html`).
- Refined chat panel layouts to provide comfortable vertical spacing, proper alignment between the textarea input and the Send button, and soft pastel-colored Accept/Reject buttons with subtle hover interactions.
- Styled Task Complete indicator as a clean, centered light grey description text.
- Replaced the simple typing loading dots with a custom agent typing bubble featuring a clean, borderless robot avatar, proper left margin, and wave-bouncing dots.

## [0.1.0]

- Initial release of Operant.
- Pluggable LLM backends (Anthropic, OpenAI, Ollama).
- Codebase indexing using Tree-sitter and LanceDB vector store.
- Structured AI code editing and WorkspaceEdit application.
- Multi-agent context handoff with token budget monitoring.
- `@file` mentions with autocomplete dropdown in webview.
- Safe Terminal command execution tool with confirmation.
- Memory leak and sidecar process cleanup on reload.
- Status bar loading indicators for cold-starting embedding models.
- Native hybrid search over codebase vector and keyword indexes.
