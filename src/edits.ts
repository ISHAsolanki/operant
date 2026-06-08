import * as path from 'path';
import * as vscode from 'vscode';

export const proposedContentsMap = new Map<string, string>();

export class ProposedContentProvider implements vscode.TextDocumentContentProvider {
  provideTextDocumentContent(uri: vscode.Uri): string {
    return proposedContentsMap.get(uri.path) || '';
  }
}

export interface EditInstruction {
  file: string;
  operation: 'replace' | 'insert' | 'delete';
  start_line: number;
  end_line: number;
  new_content: string;
}

export function applyEditToText(original: string, edit: EditInstruction): string {
  const lines = original.split('\n');
  const startIdx = Math.max(0, edit.start_line - 1);
  const endIdx = Math.max(0, edit.end_line - 1);

  switch (edit.operation) {
    case 'replace': {
      const before = lines.slice(0, startIdx);
      const after = lines.slice(endIdx + 1);
      const inserted = edit.new_content.split('\n');
      return [...before, ...inserted, ...after].join('\n');
    }
    case 'insert': {
      const before = lines.slice(0, startIdx);
      const after = lines.slice(startIdx);
      const inserted = edit.new_content.split('\n');
      return [...before, ...inserted, ...after].join('\n');
    }
    case 'delete': {
      const before = lines.slice(0, startIdx);
      const after = lines.slice(endIdx + 1);
      return [...before, ...after].join('\n');
    }
    default:
      return original;
  }
}

async function ensureFileExists(fileUri: vscode.Uri): Promise<void> {
  try {
    await vscode.workspace.fs.stat(fileUri);
  } catch {
    const parentUri = vscode.Uri.joinPath(fileUri, '..');
    await vscode.workspace.fs.createDirectory(parentUri);
    await vscode.workspace.fs.writeFile(fileUri, new Uint8Array());
  }
}

async function openTextDocumentWithRetry(fileUri: vscode.Uri, retries = 5, delay = 100): Promise<vscode.TextDocument> {
  for (let i = 0; i < retries; i++) {
    try {
      const doc = await vscode.workspace.openTextDocument(fileUri);
      return doc;
    } catch (err) {
      if (i === retries - 1) {
        throw err;
      }
      await new Promise(resolve => setTimeout(resolve, delay));
    }
  }
  throw new Error(`Failed to open document ${fileUri.fsPath}`);
}

export async function showDiffPreview(
  edit: EditInstruction,
  workspaceUri: vscode.Uri
): Promise<void> {
  const fileUri = vscode.Uri.joinPath(workspaceUri, edit.file);
  await ensureFileExists(fileUri);
  const original = await openTextDocumentWithRetry(fileUri);
  const proposed = applyEditToText(original.getText(), edit);
  const key = `/${edit.file}`;
  proposedContentsMap.set(key, proposed);
  const proposedUri = vscode.Uri.parse(`operant-diff:${key}`);

  await vscode.commands.executeCommand(
    'vscode.diff',
    fileUri,
    proposedUri,
    `AI Edit: ${edit.file}`,
    { preview: true }
  );
}

function buildRange(doc: vscode.TextDocument, edit: EditInstruction): vscode.Range {
  const startLine = Math.max(0, edit.start_line - 1);
  const endLine = Math.min(Math.max(0, edit.end_line - 1), doc.lineCount - 1);
  const startChar = 0;
  const endChar = doc.lineAt(endLine).text.length;
  return new vscode.Range(startLine, startChar, endLine, endChar);
}

export async function applyStructuredEdits(
  edits: EditInstruction[],
  workspaceUri: vscode.Uri,
  preview: boolean = true,
  stepId?: string,
  callback?: (result: any) => void
): Promise<boolean> {
  if (edits.length === 0) {
    if (callback && stepId) {
      callback({ type: 'editApplied', step_id: stepId, files: [] });
    }
    return true;
  }

  const workspaceRoot = workspaceUri.fsPath;
  const validEdits: EditInstruction[] = [];

  for (const edit of edits) {
    const normalized = path.normalize(edit.file);
    if (normalized.startsWith('..') || path.isAbsolute(normalized)) {
      vscode.window.showErrorMessage(`Path traversal blocked: ${edit.file}`);
      if (callback && stepId) {
        callback({ type: 'editFailed', step_id: stepId, error: `Path traversal blocked: ${edit.file}` });
      }
      return false;
    }
    const resolved = path.resolve(workspaceRoot, edit.file);
    if (!resolved.startsWith(workspaceRoot + path.sep) && resolved !== workspaceRoot) {
      vscode.window.showErrorMessage(`Path escapes workspace: ${edit.file}`);
      if (callback && stepId) {
        callback({ type: 'editFailed', step_id: stepId, error: `Path escapes workspace: ${edit.file}` });
      }
      return false;
    }

    try {
      const fileUri = vscode.Uri.joinPath(workspaceUri, edit.file);
      await ensureFileExists(fileUri);
      const doc = await openTextDocumentWithRetry(fileUri);
      if (edit.start_line > doc.lineCount || edit.start_line < 1) {
        vscode.window.showWarningMessage(
          `Skipped invalid edit in ${edit.file}: start_line ${edit.start_line} is out of bounds (file has ${doc.lineCount} lines).`
        );
      } else {
        validEdits.push(edit);
      }
    } catch {
      validEdits.push(edit);
    }
  }

  if (validEdits.length === 0) {
    if (callback && stepId) {
      callback({ type: 'editApplied', step_id: stepId, files: [] });
    }
    return true;
  }

  if (preview) {
    await showDiffPreview(validEdits[0], workspaceUri);
    const choice = await vscode.window.showInformationMessage(
      `Apply ${validEdits.length} AI edit(s)?`,
      { modal: true },
      'Accept',
      'Reject'
    );
    if (choice !== 'Accept') {
      if (callback && stepId) {
        callback({ type: 'editFailed', step_id: stepId, error: 'User rejected the edits' });
      }
      return false;
    }
  }

  const wsEdit = new vscode.WorkspaceEdit();

  for (const edit of validEdits) {
    try {
      const fileUri = vscode.Uri.joinPath(workspaceUri, edit.file);
      await ensureFileExists(fileUri);
      const doc = await openTextDocumentWithRetry(fileUri);
      const range = buildRange(doc, edit);

      switch (edit.operation) {
        case 'replace':
          wsEdit.replace(fileUri, range, edit.new_content);
          break;
        case 'insert':
          wsEdit.insert(
            fileUri,
            new vscode.Position(Math.max(0, edit.start_line - 1), 0),
            edit.new_content
          );
          break;
        case 'delete':
          wsEdit.delete(fileUri, range);
          break;
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      vscode.window.showErrorMessage(
        `Edit failed for ${edit.file}:${edit.start_line} — ${msg}`
      );
      if (callback && stepId) {
        callback({ type: 'editFailed', step_id: stepId, error: msg });
      }
      return false;
    }
  }

  const applied = await vscode.workspace.applyEdit(wsEdit);
  if (!applied) {
    vscode.window.showErrorMessage('Failed to apply workspace edits');
    if (callback && stepId) {
      callback({ type: 'editFailed', step_id: stepId, error: 'Failed to apply workspace edits' });
    }
  } else {
    vscode.window.showInformationMessage(`Applied ${validEdits.length} edit(s)`);
    
    // Save modified files
    const fileURIs = validEdits.map(edit => vscode.Uri.joinPath(workspaceUri, edit.file));
    const uniqueURIs = fileURIs.filter((v, i, a) => a.findIndex(t => t.toString() === v.toString()) === i);
    const savedFiles: string[] = [];
    
    for (const uri of uniqueURIs) {
      try {
        const doc = await vscode.workspace.openTextDocument(uri);
        await doc.save();
        savedFiles.push(vscode.workspace.asRelativePath(uri));
      } catch (err) {
        console.error(`Failed to save doc ${uri.fsPath}:`, err);
      }
    }

    // Close diff tabs labeled "AI Edit:"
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

    for (const edit of validEdits) {
      proposedContentsMap.delete(`/${edit.file}`);
    }

    if (callback && stepId) {
      callback({ type: 'editApplied', step_id: stepId, files: savedFiles });
    }
  }
  return applied;
}

export function previewDiff(edits: EditInstruction[]): Array<{ file: string; added: number; removed: number }> {
  const fileSummary: Record<string, { added: number; removed: number }> = {};

  for (const edit of edits) {
    const file = edit.file;
    if (!fileSummary[file]) {
      fileSummary[file] = { added: 0, removed: 0 };
    }

    const addedLines = edit.new_content ? edit.new_content.split('\n').length : 0;
    const removedLines = edit.operation === 'insert' ? 0 : (edit.end_line - edit.start_line + 1);

    if (edit.operation === 'insert') {
      fileSummary[file].added += addedLines;
    } else if (edit.operation === 'delete') {
      fileSummary[file].removed += removedLines;
    } else if (edit.operation === 'replace') {
      fileSummary[file].added += addedLines;
      fileSummary[file].removed += removedLines;
    }
  }

  return Object.entries(fileSummary).map(([file, counts]) => ({
    file,
    added: counts.added,
    removed: counts.removed
  }));
}
