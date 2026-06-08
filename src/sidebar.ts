import * as cp from 'child_process';
import * as vscode from 'vscode';
import { applyStructuredEdits, EditInstruction, previewDiff, showDiffPreview, proposedContentsMap } from './edits';
import { ProviderConfig, SidecarManager } from './sidecar';
import { TerminalTool } from './terminal';

const PROVIDER_MODELS: Record<string, string[]> = {
  anthropic: ['claude-sonnet-4-6', 'claude-haiku-4-5'],
  ollama: ['llama3.2:latest', 'llama3:latest', 'qwen2.5-coder:7b', 'deepseek-coder-v2:16b', 'codellama:13b'],
  openai: ['gpt-4o', 'gpt-4o-mini']
};

export class SidebarProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = 'operantPanel.chatView';

  private view?: vscode.WebviewView;
  private sidecar: SidecarManager;
  private extensionUri: vscode.Uri;
  private context: vscode.ExtensionContext;
  private messageHistory: Array<{ role: string; content: string }> = [];
  private sessionId: string;
  private sessionGoal = '';

  constructor(
    extensionUri: vscode.Uri,
    sidecar: SidecarManager,
    context: vscode.ExtensionContext
  ) {
    this.extensionUri = extensionUri;
    this.sidecar = sidecar;
    this.context = context;
    this.sessionId = `session-${Date.now()}`;
  }

  resolveWebviewView(
    webviewView: vscode.WebviewView,
    _context: vscode.WebviewViewResolveContext,
    _token: vscode.CancellationToken
  ): void {
    this.view = webviewView;

    webviewView.webview.options = {
      enableScripts: true,
      localResourceRoots: [vscode.Uri.joinPath(this.extensionUri, 'webview')]
    };

    webviewView.webview.html = this.getHtml(webviewView.webview);

    webviewView.webview.onDidReceiveMessage(async (msg) => {
      if (msg.type === 'userMessage') {
        await this.sendToAgent(msg.text, msg.mode);
      } else if (msg.type === 'requestFiles') {
        await this.sendFilesList();
      } else if (msg.type === 'modeChange') {
        await this.context.globalState.update('operant.mode', msg.mode);
      } else if (msg.type === 'modelChange') {
        await this.context.globalState.update('operant.provider', msg.provider);
        await this.context.globalState.update('operant.model', msg.model);
        // Re-fetch API key from SecretStorage
        const apiKeyName = msg.provider === 'openai' ? 'operant.openaiApiKey' : 'operant.anthropicApiKey';
        await this.context.secrets.get(apiKeyName);
        vscode.window.showInformationMessage(`Model switched to ${msg.provider} / ${msg.model}`);
      } else if (msg.type === 'requestSetApiKey') {
        await vscode.commands.executeCommand('operant.setApiKey');
        const hasAnthropicKey = !!(await this.context.secrets.get('operant.anthropicApiKey'));
        const hasOpenaiKey = !!(await this.context.secrets.get('operant.openaiApiKey'));
        webviewView.webview.postMessage({
          type: 'apiKeyStatus',
          hasAnthropicKey,
          hasOpenaiKey
        });
      } else if (msg.type === 'requestInitialState') {
        const providerConfig = await this.getProviderConfig();
        const mode = this.context.globalState.get<string>('operant.mode', 'chat');
        const hasAnthropicKey = !!(await this.context.secrets.get('operant.anthropicApiKey'));
        const hasOpenaiKey = !!(await this.context.secrets.get('operant.openaiApiKey'));
        webviewView.webview.postMessage({
          type: 'initialState',
          provider: providerConfig.provider,
          model: providerConfig.model,
          hasAnthropicKey,
          hasOpenaiKey
        });
        webviewView.webview.postMessage({
          type: 'init',
          settings: {
            provider: providerConfig.provider,
            model: providerConfig.model,
            mode: mode
          }
        });

        // Query local Ollama models dynamically
        try {
          const resp = await fetch('http://127.0.0.1:11434/api/tags');
          if (resp.ok) {
            const data = (await resp.json()) as { models: Array<{ name: string }> };
            const models = data.models.map((m) => m.name);
            webviewView.webview.postMessage({
              type: 'ollamaModels',
              models: models
            });
          }
        } catch {
          // Ollama not running or query failed
        }
      } else if (msg.type === 'runCommand') {
        if (!TerminalTool.isSafe(msg.command)) {
          webviewView.webview.postMessage({
            type: 'commandOutput',
            status: 'failed',
            output: `Command rejected: "${msg.command}" is not in the security allowlist.`,
            exitCode: 1
          });
          return;
        }
        const workspaceFolder = vscode.workspace.workspaceFolders?.[0];
        if (workspaceFolder) {
          const cwd = workspaceFolder.uri.fsPath;
          webviewView.webview.postMessage({ type: 'commandOutput', status: 'running', output: '' });
          
          cp.exec(msg.command, { cwd }, (error, stdout, stderr) => {
            const output = stdout + stderr;
            const exitCode = error ? (error.code ?? 1) : 0;
            webviewView.webview.postMessage({
              type: 'commandOutput',
              status: 'done',
              output: output,
              exitCode: exitCode
            });
          });
        }
      } else if (msg.type === 'applyEdits') {
        const workspaceFolder = vscode.workspace.workspaceFolders?.[0];
        if (workspaceFolder && msg.edits) {
          const success = await applyStructuredEdits(msg.edits, workspaceFolder.uri, msg.preview !== false);
          webviewView.webview.postMessage({
            type: 'editsApplied',
            success
          });
        }
      } else if (msg.type === 'confirmEdit') {
        const workspaceFolder = vscode.workspace.workspaceFolders?.[0];
        if (workspaceFolder && msg.edits) {
          await applyStructuredEdits(
            msg.edits,
            workspaceFolder.uri,
            false,
            msg.step_id,
            (result) => {
              this.view?.webview.postMessage(result);
            }
          );
        }
      } else if (msg.type === 'rejectEdit') {
        if (msg.edits) {
          for (const edit of msg.edits) {
            proposedContentsMap.delete(`/${edit.file}`);
          }
        }
        try {
          const tabsToClose: vscode.Tab[] = [];
          for (const group of vscode.window.tabGroups.all) {
            for (const tab of group.tabs) {
              if (tab.label.startsWith("AI Edit:")) {
                tabsToClose.push(tab);
              }
            }
          }
          if (tabsToClose.length > 0) {
            await vscode.window.tabGroups.close(tabsToClose);
          }
        } catch (err) {
          console.error('Error closing diff tabs:', err);
        }
        this.view?.webview.postMessage({
          type: 'editRejected',
          step_id: msg.step_id
        });
      } else if (msg.type === 'executeStep') {
        await this.executeStep(msg.session_id, msg.step_id, msg.step_title);
      } else if (msg.type === 'openPreview') {
        const workspaceFolder = vscode.workspace.workspaceFolders?.[0];
        if (workspaceFolder) {
          const resolvedPath = vscode.Uri.joinPath(workspaceFolder.uri, msg.file).fsPath;
          await vscode.env.openExternal(vscode.Uri.file(resolvedPath));
        }
      }
    });
  }

  private async getProviderConfig(): Promise<ProviderConfig> {
    const provider = this.context.globalState.get<'anthropic' | 'ollama' | 'openai'>(
      'operant.provider',
      'anthropic'
    );
    const model = this.context.globalState.get<string>('operant.model', '');
    const defaults: Record<string, string> = {
      anthropic: 'claude-sonnet-4-6',
      ollama: 'llama3.2:latest',
      openai: 'gpt-4o'
    };
    return { provider, model: model || defaults[provider] };
  }

  private getHtml(webview: vscode.Webview): string {
    const htmlPath = vscode.Uri.joinPath(this.extensionUri, 'webview', 'index.html');
    let htmlContent = '';
    try {
      const fs = require('fs');
      htmlContent = fs.readFileSync(htmlPath.fsPath, 'utf8');
    } catch (err) {
      return `Failed to load HTML: ${err}`;
    }

    const nonce = getNonce();

    htmlContent = htmlContent
      .replace(/\${webview\.cspSource}/g, webview.cspSource)
      .replace(/\${nonce}/g, nonce);

    return htmlContent;
  }

  private async sendToAgent(text: string, mode: string = 'chat'): Promise<void> {
    if (!this.view) {
      return;
    }

    if (!this.sessionGoal) {
      this.sessionGoal = text;
    }

    this.messageHistory.push({ role: 'user', content: text });

    try {
      const providerConfig = await this.getProviderConfig();
      let apiKey: string | undefined;

      if (providerConfig.provider === 'anthropic') {
        apiKey = (await this.context.secrets.get('operant.anthropicApiKey')) ?? undefined;
      } else if (providerConfig.provider === 'openai') {
        apiKey = (await this.context.secrets.get('operant.openaiApiKey')) ?? undefined;
      }

      const openFiles = vscode.workspace.textDocuments
        .filter((d) => !d.isUntitled)
        .map((d) => d.uri.fsPath);

      const enrichedText = await this.enrichTextWithMentions(text);

      const response = await this.sidecar.query(enrichedText, this.messageHistory.slice(0, -1), {
        apiKey,
        openFiles,
        sessionId: this.sessionId,
        goal: this.sessionGoal,
        provider: providerConfig,
        mode: mode
      });

      if (!response.ok) {
        throw new Error(`Sidecar returned ${response.status}`);
      }

      await this.handleStreamingResponse(response, mode);

      this.messageHistory.push({
        role: 'assistant',
        content: this.lastAssistantText ?? ''
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.view.webview.postMessage({ type: 'systemMessage', text: `Error: ${msg}` });
    }
  }

  private lastAssistantText = '';

  private async handleStreamingResponse(response: Response, mode: string): Promise<{ edits: EditInstruction[], command?: string }> {
    const pendingEdits: EditInstruction[] = [];
    let pendingCommand: string | undefined;

    if (!this.view || !response.body) {
      return { edits: pendingEdits };
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    this.lastAssistantText = '';
    let lastSentLength = 0;

    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() ?? '';

      for (const line of lines) {
        if (!line.trim()) {
          continue;
        }
        try {
          const event = JSON.parse(line) as {
            type: string;
            token?: string;
            message?: string;
            explanation?: string;
            plan?: Array<{ title: string; type: string; status: string }>;
            edits?: EditInstruction[];
            run_command?: string;
            estimated_tokens?: number;
          };

          if (event.type === 'token' && event.token) {
            this.lastAssistantText += event.token;
            
            this.view.webview.postMessage({ type: 'assistantToken', token: event.token });
          } else if (event.type === 'handoff') {
            this.view.webview.postMessage({
              type: 'handoff',
              text: event.message ?? 'Spawning fresh agent…'
            });
          } else if (event.type === 'done') {
            if (event.explanation && !this.lastAssistantText) {
              this.lastAssistantText = event.explanation;
              this.view.webview.postMessage({
                type: 'assistantToken',
                token: event.explanation
              });
            }
            if (event.edits && event.edits.length > 0) {
              pendingEdits.push(...event.edits);
              const workspaceFolder = vscode.workspace.workspaceFolders?.[0];
              if (workspaceFolder) {
                showDiffPreview(event.edits[0], workspaceFolder.uri).catch(err => {
                  console.error('Failed to show diff preview:', err);
                });
              }
            }
            if (event.run_command) {
              pendingCommand = event.run_command;
            }
            if (event.estimated_tokens) {
              this.view.webview.postMessage({
                type: 'tokenCount',
                used: event.estimated_tokens,
                limit: 200000
              });
            }
            this.view.webview.postMessage({
              type: 'assistantDone',
              explanation: event.explanation,
              plan: event.plan ?? [],
              edits: event.edits ?? [],
              diffSummary: previewDiff(event.edits ?? []),
              run_command: event.run_command
            });
          } else if (event.type === 'plan') {
            this.view.webview.postMessage(event);
          } else if (event.type === 'contextUsed') {
            this.view.webview.postMessage(event);
          } else if (event.type === 'error') {
            this.view.webview.postMessage({
              type: 'systemMessage',
              text: event.message ?? 'Unknown streaming error'
            });
          }
        } catch {
          // skip malformed lines
        }
      }
    }

    if (!this.lastAssistantText) {
      this.view.webview.postMessage({ type: 'assistantDone', edits: [], plan: [] });
    }

    return { edits: pendingEdits, command: pendingCommand };
  }

  private async enrichTextWithMentions(text: string): Promise<string> {
    const matches = text.match(/@(\S+)/g);
    if (!matches) {
      return text;
    }

    let enriched = text;
    const workspaceFolder = vscode.workspace.workspaceFolders?.[0];
    if (!workspaceFolder) {
      return text;
    }

    for (const match of matches) {
      const relPath = match.slice(1);
      const fileUri = vscode.Uri.joinPath(workspaceFolder.uri, relPath);
      try {
        const fileData = await vscode.workspace.fs.readFile(fileUri);
        const content = new TextDecoder().decode(fileData);
        enriched += `\n\n=== Attached File Context: ${relPath} ===\n${content}\n`;
      } catch (err) {
        // ignore
      }
    }
    return enriched;
  }

  private async sendFilesList(): Promise<void> {
    if (!this.view) {
      return;
    }
    const files = await vscode.workspace.findFiles('**/*', '**/node_modules/**');
    const relPaths = files
      .map(f => vscode.workspace.asRelativePath(f))
      .filter(p => this.shouldIncludeFile(p));
    this.view.webview.postMessage({ type: 'filesList', files: relPaths });
  }

  private shouldIncludeFile(fileName: string): boolean {
    const ignoredDirs = new Set([
      'node_modules',
      '.git',
      'dist',
      'build',
      '.operantindex',
      '.venv',
      '__pycache__'
    ]);
    const parts = fileName.split('/');
    if (parts.some((p) => ignoredDirs.has(p))) {
      return false;
    }
    if (fileName.endsWith('.min.js')) {
      return false;
    }
    const extIdx = fileName.lastIndexOf('.');
    if (extIdx === -1) {
      return false;
    }
    const ext = fileName.substring(extIdx);
    const indexable = ['.py', '.ts', '.tsx', '.js', '.jsx', '.go', '.rs', '.java', '.md'];
    return indexable.includes(ext);
  }

  resetSession(): void {
    this.sessionId = `session-${Date.now()}`;
    this.sessionGoal = '';
    this.messageHistory = [];
  }

  private async executeStep(sessionId: string, stepId: string, stepTitle: string): Promise<void> {
    if (!this.view) {
      return;
    }

    try {
      const providerConfig = await this.getProviderConfig();
      let apiKey: string | undefined;

      if (providerConfig.provider === 'anthropic') {
        apiKey = (await this.context.secrets.get('operant.anthropicApiKey')) ?? undefined;
      } else if (providerConfig.provider === 'openai') {
        apiKey = (await this.context.secrets.get('operant.openaiApiKey')) ?? undefined;
      }

      const response = await this.sidecar.executeStep(sessionId, stepId, stepTitle, {
        apiKey,
        provider: providerConfig
      });

      if (!response.ok) {
        throw new Error(`Sidecar returned ${response.status}`);
      }

      if (!response.body) {
        throw new Error('Response body is empty');
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let pendingEdits: EditInstruction[] = [];

      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          break;
        }

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';

        for (const line of lines) {
          if (!line.trim()) {
            continue;
          }
          try {
            const event = JSON.parse(line);
            
            if (event.type === 'token') {
              this.view.webview.postMessage({ type: 'assistantToken', token: event.token });
            } else if (event.type === 'done') {
              if (event.edits) {
                pendingEdits.push(...event.edits);
                if (event.edits.length > 0) {
                  const workspaceFolder = vscode.workspace.workspaceFolders?.[0];
                  if (workspaceFolder) {
                    showDiffPreview(event.edits[0], workspaceFolder.uri).catch(err => {
                      console.error('Failed to show diff preview:', err);
                    });
                  }
                }
              }
              if (event.estimated_tokens) {
                this.view.webview.postMessage({
                  type: 'tokenCount',
                  used: event.estimated_tokens,
                  limit: 200000
                });
              }
              this.view.webview.postMessage({
                type: 'assistantDone',
                explanation: event.explanation,
                plan: event.plan ?? [],
                edits: event.edits ?? [],
                diffSummary: previewDiff(event.edits ?? []),
                run_command: event.run_command,
                step_id: stepId
              });
            } else {
              this.view.webview.postMessage(event);
            }
          } catch {
            // skip malformed lines
          }
        }
      }


    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      this.view.webview.postMessage({
        type: 'editFailed',
        step_id: stepId,
        error: msg
      });
    }
  }
}

export async function switchProvider(
  context: vscode.ExtensionContext,
  sidecar: SidecarManager
): Promise<void> {
  const current = context.globalState.get<string>('operant.provider', 'anthropic');

  const providerPick = await vscode.window.showQuickPick(
    [
      { label: 'Anthropic (Claude)', value: 'anthropic', description: 'Cloud — requires API key' },
      { label: 'Ollama (Local)', value: 'ollama', description: 'Offline — qwen2.5-coder' },
      { label: 'OpenAI', value: 'openai', description: 'Cloud — requires API key' }
    ],
    { title: 'Select LLM Provider', placeHolder: `Current: ${current}` }
  );

  if (!providerPick) {
    return;
  }

  const provider = providerPick.value as 'anthropic' | 'ollama' | 'openai';
  const models = PROVIDER_MODELS[provider] ?? [];
  const currentModel = context.globalState.get<string>('operant.model', models[0]);

  const modelPick = await vscode.window.showQuickPick(models, {
    title: 'Select Model',
    placeHolder: currentModel
  });

  const model = modelPick ?? models[0];
  await context.globalState.update('operant.provider', provider);
  await context.globalState.update('operant.model', model);

  if (provider === 'ollama') {
    const check = await sidecar.checkProvider({ provider: 'ollama', model });
    if (!check.available) {
      vscode.window.showWarningMessage(
        `Ollama not ready: ${check.message}. Run: ollama serve && ollama pull ${model}`
      );
    }
  }

  vscode.window.showInformationMessage(`Operant provider: ${provider} / ${model}`);
}

function getNonce(): string {
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
  let nonce = '';
  for (let i = 0; i < 32; i++) {
    nonce += chars.charAt(Math.floor(Math.random() * chars.length));
  }
  return nonce;
}
