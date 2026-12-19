// =============================================
//  CONFIG
// =============================================
const API_BASE = "";           // same origin as FastAPI
const LS_KEY_API  = "rag_api_key";
const LS_KEY_SID  = "rag_session_id";
const LS_KEY_WORKSPACE = "rag_workspace_id";
const LS_KEY_THEME = "rag_theme";
const LS_KEY_SIDEBAR_WIDTH = "rag_sidebar_width";
const LS_KEY_SIDEBAR_COLLAPSED = "rag_sidebar_collapsed";
const SIDEBAR_MIN_WIDTH = 240;
const SIDEBAR_MAX_WIDTH = 460;

// =============================================
//  STATE
// =============================================
let sessionId = localStorage.getItem(LS_KEY_SID) || generateSessionId();
// The workspace owns this browser's documents. It is kept across new chats
// and sent with every document request, so visitors never see each other's files.
const workspaceId = getWorkspaceId();

function randomId() {
  if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
  const bytes = new Uint8Array(16);
  crypto.getRandomValues(bytes);
  return Array.from(bytes, b => b.toString(16).padStart(2, "0")).join("");
}

function generateSessionId() {
  const id = "sess_" + randomId().replaceAll("-", "");
  localStorage.setItem(LS_KEY_SID, id);
  return id;
}

function getWorkspaceId() {
  let id = localStorage.getItem(LS_KEY_WORKSPACE);
  if (!id || !/^[A-Za-z0-9-]{16,64}$/.test(id)) {
    id = randomId();
    localStorage.setItem(LS_KEY_WORKSPACE, id);
  }
  return id;
}

function workspaceHeaders(extra = {}) {
  return { "X-Workspace-ID": workspaceId, ...extra };
}

function getApiKey() {
  return localStorage.getItem(LS_KEY_API) || "";
}

// =============================================
//  DOM REFS
// =============================================
const messagesEl      = document.getElementById("messages");
const queryInput      = document.getElementById("query-input");
const sendBtn         = document.getElementById("send-btn");
const docList         = document.getElementById("doc-list");
const chunkCount      = document.getElementById("chunk-count");
const dropZone        = document.getElementById("drop-zone");
const fileInput       = document.getElementById("file-input");
const uploadStatus    = document.getElementById("upload-status");
const settingsBtn     = document.getElementById("settings-btn");
const modalOverlay    = document.getElementById("modal-overlay");
const closeModalBtn   = document.getElementById("close-modal-btn");
const closeModalSecondaryBtn = document.getElementById("close-modal-secondary");
const saveKeyBtn      = document.getElementById("save-key-btn");
const apiKeyInput     = document.getElementById("api-key-input");
const newChatBtn      = document.getElementById("new-chat-btn");
const themeToggle     = document.getElementById("theme-toggle");
const keyStatus       = document.getElementById("key-status");
const chatTitle       = document.getElementById("chat-title");
const chatSubtitle    = document.getElementById("chat-subtitle");
const appLayout       = document.querySelector(".app-layout");
const sidebarToggle   = document.getElementById("sidebar-toggle");
const sidebarResizer  = document.getElementById("sidebar-resizer");
const commandMenu     = document.getElementById("command-menu");

let activeCommandIndex = 0;

const COMMANDS = [
  { name: "/help", description: "See all available commands", action: () => appendMessage("assistant", "### Chat commands\n\n- **/upload** — add PDF files\n- **/sources** — jump to your source list\n- **/new** or **/clear** — start a fresh conversation\n- **/key** — connect or update your OpenRouter key\n- **/theme** — switch between light and dark mode\n- **/summarize** — summarize all active PDFs\n- **/topics** — find the main topics across your PDFs") },
  { name: "/upload", description: "Add PDF files", action: () => fileInput.click() },
  { name: "/sources", description: "Jump to your source list", action: focusSources },
  { name: "/new", description: "Start a new conversation", action: startNewChat },
  { name: "/clear", description: "Clear the current conversation", action: startNewChat },
  { name: "/key", description: "Open BYOK settings", action: () => settingsBtn.click() },
  { name: "/theme", description: "Switch light or dark mode", action: () => themeToggle.click() },
  { name: "/summarize", description: "Summarize all active PDFs", action: () => sendPresetQuestion("Summarize the key ideas across all active PDFs. Use concise bullet points and cite sources.") },
  { name: "/topics", description: "Find the main topics", action: () => sendPresetQuestion("What are the main topics across all active PDFs? Group related themes and cite sources.") },
];

// =============================================
//  SETTINGS MODAL
// =============================================
function openKeyModal() {
  apiKeyInput.value = getApiKey();
  modalOverlay.classList.add("open");
  window.setTimeout(() => apiKeyInput.focus(), 180);
}

function closeKeyModal() {
  modalOverlay.classList.remove("open");
}

settingsBtn.addEventListener("click", openKeyModal);
closeModalBtn.addEventListener("click", closeKeyModal);
closeModalSecondaryBtn.addEventListener("click", closeKeyModal);

saveKeyBtn.addEventListener("click", () => {
  const key = apiKeyInput.value.trim();
  if (key) localStorage.setItem(LS_KEY_API, key);
  else localStorage.removeItem(LS_KEY_API);
  updateKeyStatus();
  closeKeyModal();
});

modalOverlay.addEventListener("click", (e) => {
  if (e.target === modalOverlay) closeKeyModal();
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && modalOverlay.classList.contains("open")) closeKeyModal();
});

// =============================================
//  THEME
// =============================================
function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  themeToggle.setAttribute("aria-label", `Switch to ${theme === "dark" ? "light" : "dark"} mode`);
}

themeToggle.addEventListener("click", () => {
  const nextTheme = document.documentElement.dataset.theme === "light" ? "dark" : "light";
  localStorage.setItem(LS_KEY_THEME, nextTheme);
  applyTheme(nextTheme);
});

function updateKeyStatus() {
  keyStatus.textContent = getApiKey() ? "OpenRouter connected" : "OpenRouter not connected";
}

// =============================================
//  SIDEBAR CUSTOMIZATION
// =============================================
function clampSidebarWidth(width) {
  return Math.min(SIDEBAR_MAX_WIDTH, Math.max(SIDEBAR_MIN_WIDTH, width));
}

function setSidebarWidth(width, save = false) {
  const nextWidth = clampSidebarWidth(width);
  appLayout.style.setProperty("--sidebar-w", `${nextWidth}px`);
  sidebarResizer.setAttribute("aria-valuenow", String(nextWidth));
  if (save) localStorage.setItem(LS_KEY_SIDEBAR_WIDTH, String(nextWidth));
}

function setSidebarCollapsed(collapsed, save = false) {
  const canCollapse = window.matchMedia("(min-width: 721px)").matches;
  const shouldCollapse = canCollapse && collapsed;
  appLayout.classList.toggle("sidebar-collapsed", shouldCollapse);
  sidebarToggle.setAttribute("aria-label", shouldCollapse ? "Expand sidebar" : "Collapse sidebar");
  sidebarToggle.setAttribute("title", shouldCollapse ? "Expand sidebar" : "Collapse sidebar");
  if (save) localStorage.setItem(LS_KEY_SIDEBAR_COLLAPSED, String(collapsed));
}

sidebarToggle.addEventListener("click", () => {
  setSidebarCollapsed(!appLayout.classList.contains("sidebar-collapsed"), true);
});

sidebarResizer.addEventListener("pointerdown", (event) => {
  if (appLayout.classList.contains("sidebar-collapsed")) return;
  event.preventDefault();
  appLayout.classList.add("resizing");
  sidebarResizer.setPointerCapture(event.pointerId);
});

sidebarResizer.addEventListener("pointermove", (event) => {
  if (!appLayout.classList.contains("resizing")) return;
  setSidebarWidth(event.clientX);
});

function finishResize(event) {
  if (!appLayout.classList.contains("resizing")) return;
  appLayout.classList.remove("resizing");
  const currentWidth = Number.parseInt(appLayout.style.getPropertyValue("--sidebar-w"), 10) || 316;
  setSidebarWidth(Number.isFinite(event.clientX) ? event.clientX : currentWidth, true);
}

sidebarResizer.addEventListener("pointerup", finishResize);
sidebarResizer.addEventListener("pointercancel", finishResize);
sidebarResizer.addEventListener("keydown", (event) => {
  const currentWidth = Number.parseInt(appLayout.style.getPropertyValue("--sidebar-w"), 10) || 316;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    setSidebarWidth(currentWidth + (event.key === "ArrowRight" ? 16 : -16), true);
  }
});

// =============================================
//  NEW CHAT
// =============================================
async function startNewChat() {
  // Clear local session memory on the server
  await fetch(`${API_BASE}/api/session/${sessionId}/reset`, { method: "POST" });
  // Generate a fresh session ID
  sessionId = generateSessionId();
  // Clear chat UI
  messagesEl.innerHTML = "";
  appendMessage("assistant", "New chat started. Ask anything about your documents.");
}

newChatBtn.addEventListener("click", startNewChat);

// =============================================
//  DOCUMENT LIST
// =============================================
async function loadDocuments() {
  try {
    const res = await fetch(`${API_BASE}/api/documents`, { headers: workspaceHeaders() });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

    chunkCount.textContent = `${data.total_chunks} chunks`;
    updateDocumentTopic(data.documents, data.total_documents);

    docList.innerHTML = "";

    if (data.total_documents === 0) {
      docList.innerHTML = `<li class="doc-item placeholder">No documents indexed yet.</li>`;
      return;
    }

    let index = 0;
    for (const [name, count] of Object.entries(data.documents)) {
      const li = document.createElement("li");
      li.className = "doc-item";
      li.style.animationDelay = `${Math.min(index, 8) * 35}ms`;
      // Static markup only; the file name is user input, so it is set as text.
      li.innerHTML = `
        <span class="doc-icon" aria-hidden="true"><svg viewBox="0 0 24 24"><path d="M7 3.75h7.4L18.25 7.6v12.65H7z" /><path d="M14 3.75V8h4.25M10 12h5M10 15.5h5" /></svg></span>
        <span class="doc-name"></span>
        <span class="doc-chunks"></span>
        <button class="delete-btn" title="Remove from index">×</button>
      `;
      const nameEl = li.querySelector(".doc-name");
      nameEl.textContent = name;
      nameEl.title = name;
      li.querySelector(".doc-chunks").textContent = `${count} chunks`;
      const deleteBtn = li.querySelector(".delete-btn");
      deleteBtn.setAttribute("aria-label", `Remove ${name}`);
      deleteBtn.addEventListener("click", () => deleteDocument(name));
      docList.appendChild(li);
      index += 1;
    }
  } catch (err) {
    docList.innerHTML = `<li class="doc-item placeholder error">Failed to load documents.</li>`;
  }
}

function updateDocumentTopic(documents, totalDocuments) {
  if (!totalDocuments) {
    chatTitle.textContent = "Your document desk";
    chatSubtitle.textContent = "Add a PDF to begin a grounded conversation.";
    return;
  }

  const names = Object.keys(documents);
  if (totalDocuments === 1) {
    chatTitle.textContent = names[0].replace(/\.pdf$/i, "");
    chatSubtitle.textContent = "Ask questions grounded in this document.";
    return;
  }

  chatTitle.textContent = `${totalDocuments} PDFs in this conversation`;
  chatSubtitle.textContent = `${names[0]} and ${totalDocuments - 1} more source${totalDocuments === 2 ? "" : "s"}.`;
}

async function deleteDocument(name) {
  if (!confirm(`Remove "${name}" from the index?`)) return;
  const res = await fetch(`${API_BASE}/api/documents/${encodeURIComponent(name)}`, {
    method: "DELETE",
    headers: workspaceHeaders(),
  });
  if (res.ok) loadDocuments();
}

// =============================================
//  UPLOAD — DRAG & DROP + FILE INPUT
// =============================================
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});

dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));

dropZone.addEventListener("click", (e) => {
  // The visible label already opens the picker in expanded mode.
  if (!e.target.closest("label")) fileInput.click();
});

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  uploadFiles(Array.from(e.dataTransfer.files).filter(f => f.name.endsWith(".pdf")));
});

dropZone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});

fileInput.addEventListener("change", () => {
  uploadFiles(Array.from(fileInput.files));
  fileInput.value = "";
});

const STATUS_ICONS = {
  success: '<svg viewBox="0 0 24 24"><path d="m5 12.5 4.5 4.5L19 7" /></svg>',
  skipped: '<svg viewBox="0 0 24 24"><path d="M8 12h8" /></svg>',
  failed: '<svg viewBox="0 0 24 24"><path d="m7 7 10 10M17 7 7 17" /></svg>',
};

async function uploadFiles(files) {
  if (!files.length) return;

  showUploadLoading("Uploading & indexing…");

  const formData = new FormData();
  files.forEach(f => formData.append("files", f));
  formData.append("overwrite", "false");

  try {
    const res = await fetch(`${API_BASE}/api/upload`, {
      method: "POST",
      headers: workspaceHeaders(),
      body: formData,
    });
    const results = await res.json();
    if (!res.ok) {
      // Limits (size, type, document count) come back as {detail: "..."}.
      const detail = typeof results.detail === "string" ? results.detail : `HTTP ${res.status}`;
      showUploadStatusList([{ kind: "failed", text: detail }], "error");
      return;
    }

    const rows = results.map(r => {
      if (r.status === "success")
        return { kind: "success", text: `${r.source} — ${r.chunks_count} chunks (${r.duration_seconds}s)` };
      if (r.status === "skipped")
        return { kind: "skipped", text: `${r.source} — already indexed` };
      return { kind: "failed", text: `${r.source} — ${r.error_message}` };
    });

    const allOk = results.every(r => r.status !== "failed");
    showUploadStatusList(rows, allOk ? "success" : "error");
    loadDocuments();
  } catch (err) {
    showUploadStatusList([{ kind: "failed", text: `Upload failed — ${err.message}` }], "error");
  }
}

function showUploadLoading(msg) {
  uploadStatus.className = "upload-status";
  uploadStatus.innerHTML = `<span class="status-spinner" aria-hidden="true"></span> ${msg}`;
  uploadStatus.classList.remove("hidden");
}

function showUploadStatusList(rows, type) {
  uploadStatus.className = "upload-status" + (type ? ` ${type}` : "");
  const list = document.createElement("ul");
  list.className = "status-list";
  rows.forEach(row => {
    const li = document.createElement("li");
    li.className = `status-row ${row.kind}`;
    li.innerHTML = `${STATUS_ICONS[row.kind]}<span></span>`;
    li.querySelector("span").textContent = row.text;
    list.appendChild(li);
  });
  uploadStatus.innerHTML = "";
  uploadStatus.appendChild(list);
  uploadStatus.classList.remove("hidden");
  if (type === "success") setTimeout(() => uploadStatus.classList.add("hidden"), 4000);
}

// =============================================
//  CHAT
// =============================================
sendBtn.addEventListener("click", sendMessage);

queryInput.addEventListener("keydown", (e) => {
  if (!commandMenu.classList.contains("hidden")) {
    const visibleCommands = getMatchingCommands();
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      activeCommandIndex = (activeCommandIndex + (e.key === "ArrowDown" ? 1 : -1) + visibleCommands.length) % visibleCommands.length;
      renderCommandMenu();
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      closeCommandMenu();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      runCommand(visibleCommands[activeCommandIndex]);
      return;
    }
  }

  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// Auto-resize textarea
queryInput.addEventListener("input", () => {
  queryInput.style.height = "auto";
  queryInput.style.height = queryInput.scrollHeight + "px";
  activeCommandIndex = 0;
  renderCommandMenu();
});

function getMatchingCommands() {
  const query = queryInput.value.trim().toLowerCase();
  if (!query.startsWith("/")) return [];
  return COMMANDS.filter(command => command.name.startsWith(query));
}

function closeCommandMenu() {
  commandMenu.classList.add("hidden");
  commandMenu.innerHTML = "";
  queryInput.setAttribute("aria-expanded", "false");
}

function renderCommandMenu() {
  const commands = getMatchingCommands();
  if (!commands.length) {
    closeCommandMenu();
    return;
  }

  activeCommandIndex = Math.min(activeCommandIndex, commands.length - 1);
  commandMenu.innerHTML = "";
  commands.forEach((command, index) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "command-option" + (index === activeCommandIndex ? " active" : "");
    button.setAttribute("role", "option");
    button.setAttribute("aria-selected", String(index === activeCommandIndex));
    button.innerHTML = `<code>${command.name}</code><span>${command.description}</span>`;
    button.addEventListener("mouseenter", () => {
      activeCommandIndex = index;
      renderCommandMenu();
    });
    button.addEventListener("mousedown", (event) => event.preventDefault());
    button.addEventListener("click", () => runCommand(command));
    commandMenu.appendChild(button);
  });
  commandMenu.classList.remove("hidden");
  queryInput.setAttribute("aria-expanded", "true");
}

async function runCommand(command) {
  if (!command) return;
  queryInput.value = "";
  queryInput.style.height = "auto";
  closeCommandMenu();
  await command.action();
  queryInput.focus();
}

function focusSources() {
  if (appLayout.classList.contains("sidebar-collapsed")) setSidebarCollapsed(false);
  window.setTimeout(() => dropZone.focus(), 280);
}

function sendPresetQuestion(question) {
  queryInput.value = question;
  sendMessage();
}

async function sendMessage() {
  const query = queryInput.value.trim();
  if (!query) return;

  const exactCommand = COMMANDS.find(command => command.name === query.toLowerCase());
  if (exactCommand) {
    await runCommand(exactCommand);
    return;
  }

  queryInput.value = "";
  queryInput.style.height = "auto";
  sendBtn.disabled = true;

  appendMessage("user", query);
  const typingEl = appendMessage("assistant", "Thinking", true);

  try {
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        session_id: sessionId,
        workspace_id: workspaceId,
        api_key: getApiKey() || undefined,
      }),
    });

    const data = await res.json();

    typingEl.remove();

    if (!res.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map(d => d.msg).join("; ")
        : data.detail;
      appendMessage("assistant", `Error ${res.status}: ${detail}`, false, true);
      return;
    }

    // Render the answer separately from the verified source metadata returned by the API.
    const answer = String(data.answer || "").replace(/\s*\[Document:\s*[^\]]+\]/gi, "");
    const msgEl = appendMessage("assistant", answer);
    if (data.sources && data.sources.length > 0) {
      const sourcePanel = document.createElement("details");
      sourcePanel.className = "source-panel";
      const summary = document.createElement("summary");
      summary.append("Sources used ");
      const sourceCount = document.createElement("span");
      sourceCount.className = "source-count";
      sourceCount.textContent = String(data.sources.length);
      summary.appendChild(sourceCount);

      const citeEl = document.createElement("div");
      citeEl.className = "citations";
      data.sources.forEach(s => {
        const card = document.createElement("div");
        card.className = "citation-card";
        card.title = s.text_preview;
        card.textContent = `${s.source} · p.${s.page_number}`;
        const score = document.createElement("span");
        score.className = "score";
        score.textContent = `${Math.round(s.score * 100)}%`;
        card.appendChild(score);
        citeEl.appendChild(card);
      });
      sourcePanel.append(summary, citeEl);
      msgEl.appendChild(sourcePanel);
    }

  } catch (err) {
    typingEl.remove();
    appendMessage("assistant", `Network error: ${err.message}`, false, true);
  } finally {
    sendBtn.disabled = false;
    queryInput.focus();
  }
}

// =============================================
//  HELPERS
// =============================================
function appendMessage(role, text, isTyping = false, isError = false) {
  const welcome = messagesEl.querySelector(".welcome-state");
  if (welcome) welcome.remove();
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble" + (isTyping ? " typing" : "") + (isError ? " error" : "");
  if (isTyping) {
    bubble.setAttribute("role", "status");
    bubble.setAttribute("aria-label", text);
    bubble.innerHTML = '<span class="typing-dots" aria-hidden="true"><span></span><span></span><span></span></span>';
  } else if (role === "assistant") {
    bubble.classList.add("markdown-content");
    bubble.innerHTML = renderMarkdown(text);
  } else {
    bubble.textContent = text;
  }

  wrapper.appendChild(bubble);
  messagesEl.appendChild(wrapper);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return wrapper;
}

// =============================================
//  SAFE MARKDOWN RENDERING
// =============================================
function escapeHtml(value) {
  return value
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatInline(value) {
  return escapeHtml(value)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*]+)\*/g, "<em>$1</em>");
}

function isTableDivider(line) {
  return /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/.test(line);
}

function tableCells(line) {
  return line.trim().replace(/^\||\|$/g, "").split("|").map(cell => cell.trim());
}

function renderMarkdown(markdown) {
  const lines = String(markdown).replace(/\r\n/g, "\n").split("\n");
  const output = [];
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];

    if (!line.trim()) {
      index += 1;
      continue;
    }

    if (line.includes("|") && index + 1 < lines.length && isTableDivider(lines[index + 1])) {
      const headers = tableCells(line);
      index += 2;
      const rows = [];
      while (index < lines.length && lines[index].includes("|") && lines[index].trim()) {
        rows.push(tableCells(lines[index]));
        index += 1;
      }
      output.push(`<div class="table-scroll"><table><thead><tr>${headers.map(cell => `<th>${formatInline(cell)}</th>`).join("")}</tr></thead><tbody>${rows.map(row => `<tr>${headers.map((_, cellIndex) => `<td>${formatInline(row[cellIndex] || "")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`);
      continue;
    }

    const heading = line.match(/^(#{1,3})\s+(.+)$/);
    if (heading) {
      const level = heading[1].length + 2;
      output.push(`<h${level}>${formatInline(heading[2])}</h${level}>`);
      index += 1;
      continue;
    }

    if (/^[-*]\s+/.test(line)) {
      const items = [];
      while (index < lines.length && /^[-*]\s+/.test(lines[index])) {
        items.push(`<li>${formatInline(lines[index].replace(/^[-*]\s+/, ""))}</li>`);
        index += 1;
      }
      output.push(`<ul>${items.join("")}</ul>`);
      continue;
    }

    const paragraph = [line];
    index += 1;
    while (index < lines.length && lines[index].trim() && !/^#{1,3}\s+/.test(lines[index]) && !/^[-*]\s+/.test(lines[index]) && !(lines[index].includes("|") && index + 1 < lines.length && isTableDivider(lines[index + 1]))) {
      paragraph.push(lines[index]);
      index += 1;
    }
    output.push(`<p>${formatInline(paragraph.join(" "))}</p>`);
  }

  return output.join("") || "<p>No answer was returned.</p>";
}

// =============================================
//  INIT
// =============================================
applyTheme(localStorage.getItem(LS_KEY_THEME) || "dark");
updateKeyStatus();
setSidebarWidth(Number.parseInt(localStorage.getItem(LS_KEY_SIDEBAR_WIDTH), 10) || 316);
setSidebarCollapsed(localStorage.getItem(LS_KEY_SIDEBAR_COLLAPSED) === "true");
window.addEventListener("resize", () => {
  setSidebarCollapsed(localStorage.getItem(LS_KEY_SIDEBAR_COLLAPSED) === "true");
});
loadDocuments();
// =============================================
//  THEMED CUSTOM CURSOR
// =============================================
(function initCustomCursor() {
  if (!window.matchMedia("(pointer: fine)").matches) return;
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;

  const root = document.documentElement;
  const ring = document.createElement("div");
  const dot = document.createElement("div");
  ring.className = "cursor-ring";
  dot.className = "cursor-dot";
  ring.setAttribute("aria-hidden", "true");
  dot.setAttribute("aria-hidden", "true");
  document.body.append(ring, dot);

  const HOVER_SEL = 'a,button,[role="button"],label,summary,.doc-item,.citation-card,.command-option,.browse-link,.drop-zone,[data-cursor-hover]';
  const TEXT_SEL = 'input,textarea,[contenteditable="true"]';

  let tx = window.innerWidth / 2, ty = window.innerHeight / 2;
  let rx = tx, ry = ty, started = false;

  window.addEventListener("mousemove", (e) => {
    tx = e.clientX; ty = e.clientY;
    if (!started) { started = true; rx = tx; ry = ty; root.classList.add("cursor-ready"); }
    const t = e.target;
    root.classList.toggle("cursor-hover", !!(t && t.closest && t.closest(HOVER_SEL)));
    root.classList.toggle("cursor-text", !!(t && t.closest && t.closest(TEXT_SEL)));
  }, { passive: true });

  window.addEventListener("mousedown", () => root.classList.add("cursor-down"), { passive: true });
  window.addEventListener("mouseup", () => root.classList.remove("cursor-down"), { passive: true });
  document.addEventListener("mouseleave", () => root.classList.remove("cursor-ready"));
  document.addEventListener("mouseenter", () => { if (started) root.classList.add("cursor-ready"); });

  (function frame() {
    rx += (tx - rx) * 0.16;
    ry += (ty - ry) * 0.16;
    dot.style.transform = `translate3d(${tx}px, ${ty}px, 0)`;
    ring.style.transform = `translate3d(${rx}px, ${ry}px, 0)`;
    requestAnimationFrame(frame);
  })();
})();
