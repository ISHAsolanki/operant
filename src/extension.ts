import * as path from 'path';
import * as vscode from 'vscode';
import { ProposedContentProvider } from './edits';
import { SidebarProvider, switchProvider } from './sidebar';
import { SidecarManager } from './sidecar';

const IGNORED_DIRS = new Set([
  'node_modules',
  '.git',
  'dist',
  'build',
  '.operantindex',
  '.venv',
  '__pycache__'
]);

let sidecarManager: SidecarManager;
let saveDebounceTimer: ReturnType<typeof setTimeout> | undefined;

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  const extensionRoot = context.extensionPath;
  sidecarManager = new SidecarManager(extensionRoot);
  context.subscriptions.push(sidecarManager);
  context.subscriptions.push({ dispose: () => sidecarManager.kill() });
  context.subscriptions.push(
    vscode.workspace.registerTextDocumentContentProvider('operant-diff', new ProposedContentProvider())
  );

  const workspaceRoot = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
  if (workspaceRoot) {
    try {
      await sidecarManager.start(workspaceRoot);
      vscode.window.withProgress(
        { location: vscode.ProgressLocation.Notification, title: 'Operant: Indexing workspace…' },
        async () => {
          await sidecarManager.indexWorkspace();
        }
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      vscode.window.showWarningMessage(
        `Operant sidecar failed to start: ${msg}. Install Python deps: pip install -r requirements.txt`
      );
    }
  }

  const sidebarProvider = new SidebarProvider(
    context.extensionUri,
    sidecarManager,
    context
  );

  context.subscriptions.push(
    vscode.window.registerWebviewViewProvider(
      SidebarProvider.viewType,
      sidebarProvider,
      { webviewOptions: { retainContextWhenHidden: true } }
    )
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('operant.chat', async () => {
      await vscode.commands.executeCommand('operantPanel.chatView.focus');
    }),

    vscode.commands.registerCommand('operant.editSelection', async () => {
      const editor = vscode.window.activeTextEditor;
      if (!editor || editor.selection.isEmpty) {
        vscode.window.showWarningMessage('Select some code first');
        return;
      }
      await vscode.commands.executeCommand('operantPanel.chatView.focus');
      vscode.window.showInformationMessage('Selection ready — ask Operant to edit it.');
    }),

    vscode.commands.registerCommand('operant.indexWorkspace', async () => {
      await sidecarManager.indexWorkspace();
      vscode.window.showInformationMessage('Workspace indexing started');
    }),

    vscode.commands.registerCommand('operant.setApiKey', async () => {
      const provider = context.globalState.get<string>('operant.provider', 'anthropic');
      const keyName = provider === 'openai' ? 'operant.openaiApiKey' : 'operant.anthropicApiKey';
      const label = provider === 'openai' ? 'OpenAI' : 'Anthropic';

      const key = await vscode.window.showInputBox({
        prompt: `Enter your ${label} API key`,
        password: true,
        ignoreFocusOut: true
      });
      if (key) {
        await context.secrets.store(keyName, key);
        vscode.window.showInformationMessage(`${label} API key saved securely`);
      }
    }),

    vscode.commands.registerCommand('operant.switchProvider', async () => {
      await switchProvider(context, sidecarManager);
    }),

    vscode.commands.registerCommand('operant.newSession', () => {
      sidebarProvider.resetSession();
      vscode.window.showInformationMessage('Operant: New session started');
    })
  );

  context.subscriptions.push(
    vscode.workspace.onDidSaveTextDocument(async (doc) => {
      if (!shouldIndex(doc.fileName)) {
        return;
      }
      if (saveDebounceTimer) {
        clearTimeout(saveDebounceTimer);
      }
      saveDebounceTimer = setTimeout(async () => {
        await sidecarManager.indexFile(doc.fileName);
      }, 2000);
    })
  );
}

export function deactivate(): void {
  if (saveDebounceTimer) {
    clearTimeout(saveDebounceTimer);
  }
  if (sidecarManager) {
    sidecarManager.kill();
  }
}

function shouldIndex(fileName: string): boolean {
  const parts = fileName.split(path.sep);
  if (parts.some((p) => IGNORED_DIRS.has(p))) {
    return false;
  }
  if (fileName.endsWith('.min.js')) {
    return false;
  }
  const ext = path.extname(fileName);
  const indexable = ['.py', '.ts', '.tsx', '.js', '.jsx', '.go', '.rs', '.java', '.md'];
  return indexable.includes(ext);
}
