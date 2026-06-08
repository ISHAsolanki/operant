import * as cp from 'child_process';
import * as http from 'http';
import * as net from 'net';
import * as path from 'path';
import * as vscode from 'vscode';

export interface ProviderConfig {
  provider: 'anthropic' | 'ollama' | 'openai';
  model: string;
}

export interface QueryOptions {
  apiKey?: string;
  openFiles?: string[];
  sessionId?: string;
  goal?: string;
  provider?: ProviderConfig;
  mode?: string;
}

/**
 * Manages the lifecycle of the Python FastAPI sidecar process.
 * Spawns the process, listens on a free local port, displays status updates,
 * and exposes HTTP client hooks to send workspace index and model query instructions.
 */
export class SidecarManager implements vscode.Disposable {
  private proc: cp.ChildProcess | undefined;
  private port: number | undefined;
  private extensionRoot: string;
  private statusBarItem: vscode.StatusBarItem | undefined;

  /**
   * Creates an instance of SidecarManager.
   * @param extensionRoot The absolute file path to the extension root.
   */
  constructor(extensionRoot: string) {
    this.extensionRoot = extensionRoot;
  }

  /**
   * Gets the active local port of the sidecar server.
   */
  getPort(): number | undefined {
    return this.port;
  }

  /**
   * Spawns the FastAPI Python sidecar process, acquires a free port,
   * configures status bar loaders, and waits for a successful health check.
   * @param workspaceRoot Absolute path of the active workspace.
   * @returns A promise resolving to the spawned server's port.
   */
  async start(workspaceRoot: string): Promise<number> {
    if (this.port) {
      return this.port;
    }

    const port = await getFreePort();
    const pythonCmd = process.platform === 'win32' ? 'python' : 'python3';
    const venvPython = path.join(this.extensionRoot, '.venv', 'bin', 'python');
    const useVenv = await fileExists(venvPython);

    this.statusBarItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 100);
    this.statusBarItem.text = "$(cloud-download) Operant: Downloading embedding model...";
    this.statusBarItem.tooltip = "Operant is downloading the sentence-transformers model (this can take 30-60s on first load)";

    this.proc = cp.spawn(
      useVenv ? venvPython : pythonCmd,
      ['-m', 'sidecar.main', '--port', String(port)],
      {
        cwd: this.extensionRoot,
        env: { ...process.env, WORKSPACE_ROOT: workspaceRoot }
      }
    );

    this.proc.stdout?.on('data', (d) => {
      const str = d.toString();
      console.log('[sidecar]', str);
      if (str.includes('STATUS: downloading_model')) {
        this.statusBarItem?.show();
      } else if (str.includes('STATUS: model_ready')) {
        this.statusBarItem?.hide();
      }
    });
    this.proc.stderr?.on('data', (d) => console.error('[sidecar]', d.toString()));
    this.proc.on('exit', (code) => {
      console.log('[sidecar] exited with code', code);
      this.port = undefined;
      this.statusBarItem?.hide();
    });

    await waitForPort(port);
    this.port = port;
    return port;
  }

  /**
   * Queries the LLM provider via the sidecar server with streaming capabilities.
   * @param message Current user message string.
   * @param history Chat history array.
   * @param options Query and model configuration parameters.
   * @returns Resolves to the HTTP Response from the sidecar endpoint.
   */
  async query(
    message: string,
    history: Array<{ role: string; content: string }>,
    options: QueryOptions = {}
  ): Promise<Response> {
    if (!this.port) {
      throw new Error('Sidecar is not running');
    }

    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (options.apiKey) {
      headers['Authorization'] = `Bearer ${options.apiKey}`;
    }

    const provider = options.provider ?? { provider: 'anthropic', model: '' };

    return fetch(`http://127.0.0.1:${this.port}/query`, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        message,
        history,
        open_files: options.openFiles ?? [],
        session_id: options.sessionId ?? 'default',
        goal: options.goal ?? '',
        provider: provider.provider,
        model: provider.model,
        mode: options.mode ?? 'chat',
        api_key: options.apiKey
      })
    });
  }

  /**
   * Triggers the execution of a specific step in the agent's proposed plan.
   * @param sessionId Active session identifier.
   * @param stepId Identifier of the target plan step.
   * @param stepTitle Title/description of the step to execute.
   * @param options Provider and authentication options.
   * @returns Resolves to the HTTP Response from the execute step endpoint.
   */
  async executeStep(
    sessionId: string,
    stepId: string,
    stepTitle: string,
    options: QueryOptions = {}
  ): Promise<Response> {
    if (!this.port) {
      throw new Error('Sidecar is not running');
    }

    const headers: Record<string, string> = { 'Content-Type': 'application/json' };
    if (options.apiKey) {
      headers['Authorization'] = `Bearer ${options.apiKey}`;
    }

    const provider = options.provider ?? { provider: 'anthropic', model: '' };

    return fetch(`http://127.0.0.1:${this.port}/execute_step`, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        session_id: sessionId,
        step_id: stepId,
        step_title: stepTitle,
        provider: provider.provider,
        model: provider.model,
        api_key: options.apiKey
      })
    });
  }

  /**
   * Verifies if the requested provider/model backend is available (e.g. checks Ollama status).
   * @param provider Configuration details for the provider.
   */
  async checkProvider(provider: ProviderConfig): Promise<{ available: boolean; message: string }> {
    if (!this.port) {
      return { available: false, message: 'Sidecar not running' };
    }
    const resp = await fetch(`http://127.0.0.1:${this.port}/providers/check`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        provider: provider.provider,
        model: provider.model || 'qwen2.5-coder:7b'
      })
    });
    const data = (await resp.json()) as { available: boolean; message: string };
    return data;
  }

  /**
   * Sends a request to the sidecar to index or update a single file.
   * @param filePath Absolute path to the file.
   */
  async indexFile(filePath: string): Promise<void> {
    if (!this.port) {
      return;
    }
    await fetch(`http://127.0.0.1:${this.port}/index`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ file_path: filePath })
    });
  }

  /**
   * Sends a request to the sidecar to run a full workspace indexing operation.
   */
  async indexWorkspace(): Promise<void> {
    if (!this.port) {
      return;
    }
    await fetch(`http://127.0.0.1:${this.port}/index`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ full: true })
    });
  }

  /**
   * Terminates the sidecar server process and disposes of workspace status indicators.
   */
  kill(): void {
    if (this.statusBarItem) {
      this.statusBarItem.dispose();
      this.statusBarItem = undefined;
    }
    if (this.proc) {
      try {
        this.proc.kill('SIGKILL');
      } catch (err) {
        // ignore
      }
      this.proc = undefined;
      this.port = undefined;
    }
  }

  dispose(): void {
    this.kill();
  }
}

async function getFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (!addr || typeof addr === 'string') {
        reject(new Error('Could not acquire free port'));
        return;
      }
      const port = addr.port;
      server.close(() => resolve(port));
    });
    server.on('error', reject);
  });
}

async function waitForPort(port: number, timeoutMs = 15000): Promise<void> {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    try {
      await new Promise<void>((resolve, reject) => {
        const req = http.get(`http://127.0.0.1:${port}/health`, (res) => {
          if (res.statusCode === 200) {
            resolve();
          } else {
            reject(new Error(`Health check returned ${res.statusCode}`));
          }
        });
        req.on('error', reject);
        req.setTimeout(1000, () => {
          req.destroy();
          reject(new Error('Health check timeout'));
        });
      });
      return;
    } catch {
      await sleep(300);
    }
  }
  throw new Error(`Sidecar did not start on port ${port} within ${timeoutMs}ms`);
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function fileExists(filePath: string): Promise<boolean> {
  try {
    await vscode.workspace.fs.stat(vscode.Uri.file(filePath));
    return true;
  } catch {
    return false;
  }
}
