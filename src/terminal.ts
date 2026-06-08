import * as vscode from 'vscode';

/**
 * Utility tool to handle command execution within the dedicated extension terminal,
 * implementing a security allowlist to prevent arbitrary code execution by the agent.
 */
export class TerminalTool {
  /** Allowlist of safe test and navigation commands */
  private static readonly ALLOWLIST = [
    'npm test',
    'npm run test',
    'pytest',
    'python -m unittest',
    'go test',
    'cargo test',
    'git status',
    'git diff',
    'ls',
    'pwd'
  ];

  /**
   * Checks whether a given command starts with or matches a permitted command in the ALLOWLIST.
   * @param command The input command string to validate.
   * @returns True if the command is safe to execute, false otherwise.
   */
  static isSafe(command: string): boolean {
    const trimmed = command.trim();
    return this.ALLOWLIST.some(allowed => 
      trimmed === allowed || trimmed.startsWith(allowed + ' ')
    );
  }

  /**
   * Spawns or restores the "Operant Terminal" and sends the verified command to it.
   * Displays an error prompt if the command violates safety restrictions.
   * @param command The command to execute.
   */
  static execute(command: string): void {
    if (!this.isSafe(command)) {
      vscode.window.showErrorMessage(`Rejected execution of unsafe command: "${command}"`);
      return;
    }

    let terminal = vscode.window.terminals.find(t => t.name === 'Operant Terminal');
    if (!terminal) {
      terminal = vscode.window.createTerminal('Operant Terminal');
    }
    
    terminal.show();
    terminal.sendText(command);
  }
}
