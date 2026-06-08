(function () {
  const vscode = acquireVsCodeApi();
  const messagesEl = document.getElementById('messages');
  const inputEl = document.getElementById('input');
  const sendBtn = document.getElementById('send');
  const autocompleteList = document.getElementById('autocomplete-list');
  const modelSelect = document.getElementById('model-select');
  const keyBtn = document.getElementById('key-btn');
  const modeChat = document.getElementById('mode-chat');
  const modeAgent = document.getElementById('mode-agent');

  let currentAssistantBubble = null;
  let isStreaming = false;
  let allFiles = [];
  let filteredFiles = [];
  let activeIndex = -1;
  let currentMode = 'chat';
  let activeModel = '';
  let activeProvider = '';

  // Current active execution cards
  let activeActionCard = null;

  // Request initial configurations and files
  vscode.postMessage({ type: 'requestInitialState' });
  vscode.postMessage({ type: 'requestFiles' });

  // Mode Selection
  function selectMode(mode) {
    currentMode = mode;
    if (mode === 'chat') {
      modeChat.classList.add('active');
      modeAgent.classList.remove('active');
      inputEl.placeholder = "Ask Operant anything…";
    } else {
      modeChat.classList.remove('active');
      modeAgent.classList.add('active');
      inputEl.placeholder = "Describe a task for the Agent…";
    }
  }

  modeChat.addEventListener('click', () => selectMode('chat'));
  modeAgent.addEventListener('click', () => selectMode('agent'));

  // Model Selection
  modelSelect.addEventListener('change', () => {
    const val = modelSelect.value;
    const parts = val.split(':');
    const provider = parts[0];
    const model = parts.slice(1).join(':');
    activeProvider = provider;
    activeModel = model;
    vscode.postMessage({ type: 'changeModel', provider, model });
    updateKeyButtonVisibility();
  });

  function updateKeyButtonVisibility() {
    if (activeProvider === 'anthropic' || activeProvider === 'openai') {
      keyBtn.style.display = 'flex';
    } else {
      keyBtn.style.display = 'none';
    }
  }

  keyBtn.addEventListener('click', () => {
    vscode.postMessage({ type: 'setApiKey' });
  });

  // Markdown formatter
  function formatMarkdown(text) {
    if (!text) return '';
    
    // HTML Escaping
    let html = text
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;');

    // Code Blocks
    const codeBlockRegex = /```(\w*)\n([\s\S]*?)```/g;
    html = html.replace(codeBlockRegex, (match, lang, code) => {
      const codeId = 'code-' + Math.random().toString(36).substr(2, 9);
      return `<div class="code-block-header">
                <span class="code-block-lang">${lang || 'code'}</span>
                <button class="copy-btn" onclick="navigator.clipboard.writeText(document.getElementById('${codeId}').innerText)">Copy</button>
              </div>
              <pre><code id="${codeId}">${code.trim()}</code></pre>`;
    });

    // Inline Code
    html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

    // Bold
    html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');

    // Bullet points
    html = html.replace(/^\s*-\s+(.+)$/gm, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>');

    // Paragraphs and Line breaks
    html = html.split(/\n\n+/).map(p => {
      if (p.trim().startsWith('<pre>') || p.trim().startsWith('<ul>') || p.trim().startsWith('<div class="plan-')) {
        return p;
      }
      return `<p>${p.replace(/\n/g, '<br>')}</p>`;
    }).join('');

    return html;
  }

  function appendBubble(role, text, isMarkdown = false) {
    const bubble = document.createElement('div');
    bubble.className = 'bubble ' + role;
    
    if (isMarkdown) {
      bubble.classList.add('markdown-content');
      bubble.innerHTML = formatMarkdown(text);
    } else {
      bubble.textContent = text;
    }
    
    messagesEl.appendChild(bubble);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return bubble;
  }

  function renderPlanChecklist(plan) {
    if (!plan || plan.length === 0) return '';
    
    let html = `<div class="plan-container">
      <div class="plan-title">
        <span class="step-icon">📋</span> Execution Plan
      </div>`;
    
    plan.forEach(step => {
      let icon = '📝';
      if (step.type === 'research') icon = '🔍';
      if (step.type === 'command') icon = '💻';
      if (step.type === 'verify') icon = '✅';
      
      let statusClass = step.status || 'todo';
      
      html += `<div class="plan-step">
        <span class="step-status ${statusClass}"></span>
        <span class="step-icon">${icon}</span>
        <span class="step-text ${statusClass}">${step.title}</span>
      </div>`;
    });
    
    html += `</div>`;
    return html;
  }

  function sendMessage(customText = null, silent = false) {
    const text = customText !== null ? customText : inputEl.value.trim();
    if (!text) {
      return;
    }

    if (!silent) {
      appendBubble('user', text);
    }
    
    if (customText === null) {
      inputEl.value = '';
      inputEl.style.height = 'auto';
    }

    isStreaming = true;
    sendBtn.disabled = true;
    
    currentAssistantBubble = appendBubble('assistant', '');
    currentAssistantBubble.classList.add('typing-cursor');
    currentAssistantBubble.classList.add('markdown-content');

    vscode.postMessage({ type: 'userMessage', text, mode: currentMode });
  }

  sendBtn.addEventListener('click', () => sendMessage());

  inputEl.addEventListener('keydown', (e) => {
    if (autocompleteList.style.display === 'block') {
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        activeIndex = (activeIndex + 1) % filteredFiles.length;
        updateActiveItem();
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        activeIndex = (activeIndex - 1 + filteredFiles.length) % filteredFiles.length;
        updateActiveItem();
      } else if (e.key === 'Enter') {
        e.preventDefault();
        if (activeIndex >= 0 && activeIndex < filteredFiles.length) {
          selectFile(filteredFiles[activeIndex]);
        }
      } else if (e.key === 'Escape') {
        e.preventDefault();
        hideAutocomplete();
      }
    } else {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    }
  });

  inputEl.addEventListener('input', () => {
    inputEl.style.height = 'auto';
    inputEl.style.height = Math.min(inputEl.scrollHeight, 120) + 'px';

    const val = inputEl.value;
    const cursorIdx = inputEl.selectionStart;
    const textBeforeCursor = val.substring(0, cursorIdx);
    const match = textBeforeCursor.match(/@(\S*)$/);

    if (match) {
      const search = match[1].toLowerCase();
      filteredFiles = allFiles.filter(f => f.toLowerCase().includes(search));
      renderAutocomplete();
    } else {
      hideAutocomplete();
    }
  });

  function renderAutocomplete() {
    autocompleteList.innerHTML = '';
    if (filteredFiles.length === 0) {
      hideAutocomplete();
      return;
    }

    autocompleteList.style.display = 'block';
    activeIndex = Math.min(activeIndex, filteredFiles.length - 1);
    if (activeIndex < 0 && filteredFiles.length > 0) {
      activeIndex = 0;
    }

    filteredFiles.forEach((file, idx) => {
      const item = document.createElement('div');
      item.className = 'autocomplete-item' + (idx === activeIndex ? ' active' : '');
      item.textContent = file;
      item.addEventListener('click', () => selectFile(file));
      autocompleteList.appendChild(item);
    });
  }

  function updateActiveItem() {
    const items = autocompleteList.querySelectorAll('.autocomplete-item');
    items.forEach((item, idx) => {
      if (idx === activeIndex) {
        item.classList.add('active');
        item.scrollIntoView({ block: 'nearest' });
      } else {
        item.classList.remove('active');
      }
    });
  }

  function hideAutocomplete() {
    autocompleteList.style.display = 'none';
    activeIndex = -1;
  }

  function selectFile(file) {
    const val = inputEl.value;
    const cursorIdx = inputEl.selectionStart;
    const textBeforeCursor = val.substring(0, cursorIdx);
    const textAfterCursor = val.substring(cursorIdx);

    const beforeMatch = textBeforeCursor.replace(/@\S*$/, '');
    inputEl.value = beforeMatch + '@' + file + ' ' + textAfterCursor;

    const newCursorPos = beforeMatch.length + file.length + 2;
    inputEl.setSelectionRange(newCursorPos, newCursorPos);

    hideAutocomplete();
    inputEl.focus();
  }

  window.addEventListener('message', (event) => {
    const msg = event.data;

    if (msg.type === 'filesList') {
      allFiles = msg.files;
    } else if (msg.type === 'initialState') {
      const optionVal = msg.provider + ':' + msg.model;
      
      for (let i = 0; i < modelSelect.options.length; i++) {
        if (modelSelect.options[i].value === optionVal || modelSelect.options[i].value.startsWith(msg.provider + ':')) {
          modelSelect.selectedIndex = i;
          break;
        }
      }
      activeProvider = msg.provider;
      activeModel = msg.model;
      updateKeyButtonVisibility();
    } else if (msg.type === 'apiKeyStatus') {
      // Key status updated
    } else if (msg.type === 'assistantToken') {
      if (!currentAssistantBubble) {
        currentAssistantBubble = appendBubble('assistant', '');
        currentAssistantBubble.classList.add('typing-cursor');
        currentAssistantBubble.classList.add('markdown-content');
      }
      currentAssistantBubble.innerHTML = formatMarkdown((currentAssistantBubble.getAttribute('data-raw') || '') + msg.token);
      currentAssistantBubble.setAttribute('data-raw', (currentAssistantBubble.getAttribute('data-raw') || '') + msg.token);
      messagesEl.scrollTop = messagesEl.scrollHeight;
    } else if (msg.type === 'assistantPlan') {
      const existingPlan = currentAssistantBubble.querySelector('.plan-container');
      if (existingPlan) {
        existingPlan.remove();
      }
      const planHtml = renderPlanChecklist(msg.plan);
      currentAssistantBubble.innerHTML = planHtml + formatMarkdown(currentAssistantBubble.getAttribute('data-raw') || '');
      messagesEl.scrollTop = messagesEl.scrollHeight;
    } else if (msg.type === 'assistantDone') {
      isStreaming = false;
      sendBtn.disabled = false;
      
      if (currentAssistantBubble) {
        currentAssistantBubble.classList.remove('typing-cursor');
        
        const planHtml = renderPlanChecklist(msg.plan);
        currentAssistantBubble.innerHTML = planHtml + formatMarkdown(msg.explanation || currentAssistantBubble.getAttribute('data-raw') || '');
        
        handleAgentActions(msg.edits, msg.run_command, currentAssistantBubble);
        
        currentAssistantBubble = null;
      }
    } else if (msg.type === 'handoff') {
      appendBubble('handoff', '↻ ' + msg.text);
    } else if (msg.type === 'systemMessage') {
      appendBubble('system', msg.text);
      isStreaming = false;
      sendBtn.disabled = false;
      if (currentAssistantBubble) {
        currentAssistantBubble.classList.remove('typing-cursor');
        currentAssistantBubble = null;
      }
    } else if (msg.type === 'commandOutput') {
      if (activeActionCard) {
        let consoleBox = activeActionCard.querySelector('.console-box');
        if (!consoleBox) {
          consoleBox = document.createElement('pre');
          consoleBox.className = 'console-box';
          activeActionCard.appendChild(consoleBox);
        }
        consoleBox.textContent = (msg.status === 'running' ? 'Running command...\n' : '') + msg.output;
        
        if (msg.status === 'done') {
          const runBtn = activeActionCard.querySelector('.action-btn');
          if (runBtn) {
            runBtn.disabled = true;
            runBtn.textContent = 'Executed';
          }
          
          if (currentMode === 'agent') {
            setTimeout(() => {
              sendMessage(`[System: Command executed with exit code ${msg.exitCode}. Output:\n${msg.output}\nPlease proceed with the next step.]`, true);
            }, 1000);
          }
        }
      }
    } else if (msg.type === 'editsApplied') {
      if (activeActionCard) {
        const applyBtn = activeActionCard.querySelector('.action-btn');
        if (applyBtn) {
          applyBtn.disabled = true;
          applyBtn.textContent = msg.success ? 'Edits Applied' : 'Apply Failed';
        }
        
        if (currentMode === 'agent' && msg.success) {
          setTimeout(() => {
            sendMessage(`[System: Edits applied successfully. Please proceed with the next step.]`, true);
          }, 1000);
        }
      }
    }
  });

  function handleAgentActions(edits, command, parentBubble) {
    if (edits && edits.length > 0) {
      const card = document.createElement('div');
      card.className = 'action-card';
      
      const fileNames = edits.map(e => e.file).filter((v, i, a) => a.indexOf(v) === i);
      card.innerHTML = `
        <div class="action-title">Proposed File Edits</div>
        <div class="action-details">Modify files:\n${fileNames.map(f => '- ' + f).join('\n')}</div>
        <button class="action-btn">Apply Edits</button>
      `;
      
      const applyBtn = card.querySelector('.action-btn');
      applyBtn.addEventListener('click', () => {
        applyBtn.disabled = true;
        applyBtn.textContent = 'Applying...';
        activeActionCard = card;
        vscode.postMessage({ type: 'applyEdits', edits, preview: true });
      });
      
      parentBubble.appendChild(card);
    }
    
    if (command) {
      const card = document.createElement('div');
      card.className = 'action-card';
      card.innerHTML = `
        <div class="action-title">Proposed Command</div>
        <div class="action-details">${command}</div>
        <button class="action-btn">Run Command</button>
      `;
      
      const runBtn = card.querySelector('.action-btn');
      runBtn.addEventListener('click', () => {
        runBtn.disabled = true;
        runBtn.textContent = 'Running...';
        activeActionCard = card;
        vscode.postMessage({ type: 'runCommand', command });
      });
      
      parentBubble.appendChild(card);
    }
  }
})();
