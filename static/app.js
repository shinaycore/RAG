// =============================================
//  CONFIG
// =============================================
const API_BASE = "";           // same origin as FastAPI
const LS_KEY_API  = "rag_api_key";
const LS_KEY_SID  = "rag_session_id";

// =============================================
//  STATE
// =============================================
let sessionId = localStorage.getItem(LS_KEY_SID) || generateSessionId();

function generateSessionId() {
  const id = "sess_" + Math.random().toString(36).slice(2, 10);
  localStorage.setItem(LS_KEY_SID, id);
  return id;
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
const saveKeyBtn      = document.getElementById("save-key-btn");
const apiKeyInput     = document.getElementById("api-key-input");
const newChatBtn      = document.getElementById("new-chat-btn");

// =============================================
//  SETTINGS MODAL
// =============================================
settingsBtn.addEventListener("click", () => {
  apiKeyInput.value = getApiKey();
  modalOverlay.classList.remove("hidden");
});

closeModalBtn.addEventListener("click", () => {
  modalOverlay.classList.add("hidden");
});

saveKeyBtn.addEventListener("click", () => {
  const key = apiKeyInput.value.trim();
  if (key) localStorage.setItem(LS_KEY_API, key);
  else localStorage.removeItem(LS_KEY_API);
  modalOverlay.classList.add("hidden");
});

modalOverlay.addEventListener("click", (e) => {
  if (e.target === modalOverlay) modalOverlay.classList.add("hidden");
});

// =============================================
//  NEW CHAT
// =============================================
newChatBtn.addEventListener("click", async () => {
  // Clear local session memory on the server
  await fetch(`${API_BASE}/api/session/${sessionId}/reset`, { method: "POST" });
  // Generate a fresh session ID
  sessionId = generateSessionId();
  // Clear chat UI
  messagesEl.innerHTML = "";
  appendMessage("assistant", "🆕 New chat started. Ask me anything about your documents.");
});

// =============================================
//  DOCUMENT LIST
// =============================================
async function loadDocuments() {
  try {
    const res = await fetch(`${API_BASE}/api/documents`);
    const data = await res.json();

    chunkCount.textContent = `${data.total_chunks} chunks`;

    docList.innerHTML = "";

    if (data.total_documents === 0) {
      docList.innerHTML = `<li class="doc-item placeholder">No documents indexed yet.</li>`;
      return;
    }

    for (const [name, count] of Object.entries(data.documents)) {
      const li = document.createElement("li");
      li.className = "doc-item";
      li.innerHTML = `
        <span class="doc-name" title="${name}">📄 ${name}</span>
        <span class="doc-chunks">${count} chunks</span>
        <button class="delete-btn" title="Remove from index" data-name="${name}">🗑️</button>
      `;
      li.querySelector(".delete-btn").addEventListener("click", () => deleteDocument(name));
      docList.appendChild(li);
    }
  } catch (err) {
    docList.innerHTML = `<li class="doc-item placeholder" style="color:#e05252">Failed to load documents.</li>`;
  }
}

async function deleteDocument(name) {
  if (!confirm(`Remove "${name}" from the index?`)) return;
  const res = await fetch(`${API_BASE}/api/documents/${encodeURIComponent(name)}`, { method: "DELETE" });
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

dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  uploadFiles(Array.from(e.dataTransfer.files).filter(f => f.name.endsWith(".pdf")));
});

fileInput.addEventListener("change", () => {
  uploadFiles(Array.from(fileInput.files));
  fileInput.value = "";
});

async function uploadFiles(files) {
  if (!files.length) return;

  showUploadStatus("⏳ Uploading & indexing...", "");

  const formData = new FormData();
  files.forEach(f => formData.append("files", f));
  formData.append("overwrite", "false");

  try {
    const res = await fetch(`${API_BASE}/api/upload`, { method: "POST", body: formData });
    const results = await res.json();

    const lines = results.map(r => {
      if (r.status === "success")
        return `✅ ${r.source} — ${r.chunks_count} chunks (${r.duration_seconds}s)`;
      if (r.status === "skipped")
        return `⏭️ ${r.source} — already indexed`;
      return `❌ ${r.source} — ${r.error_message}`;
    });

    const allOk = results.every(r => r.status !== "failed");
    showUploadStatus(lines.join("\n"), allOk ? "success" : "error");
    loadDocuments();
  } catch (err) {
    showUploadStatus("❌ Upload failed: " + err.message, "error");
  }
}

function showUploadStatus(msg, type) {
  uploadStatus.textContent = msg;
  uploadStatus.className = "upload-status" + (type ? ` ${type}` : "");
  uploadStatus.classList.remove("hidden");
  if (type === "success") setTimeout(() => uploadStatus.classList.add("hidden"), 4000);
}

// =============================================
//  CHAT
// =============================================
sendBtn.addEventListener("click", sendMessage);

queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// Auto-resize textarea
queryInput.addEventListener("input", () => {
  queryInput.style.height = "auto";
  queryInput.style.height = queryInput.scrollHeight + "px";
});

async function sendMessage() {
  const query = queryInput.value.trim();
  if (!query) return;

  queryInput.value = "";
  queryInput.style.height = "auto";
  sendBtn.disabled = true;

  appendMessage("user", query);
  const typingEl = appendMessage("assistant", "⏳ Thinking...", true);

  try {
    const res = await fetch(`${API_BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        session_id: sessionId,
        api_key: getApiKey() || undefined,
      }),
    });

    const data = await res.json();

    typingEl.remove();

    if (!res.ok) {
      appendMessage("assistant", `❌ Error ${res.status}: ${data.detail}`);
      return;
    }

    // Render answer + citations
    const msgEl = appendMessage("assistant", data.answer);
    if (data.sources && data.sources.length > 0) {
      const citeEl = document.createElement("div");
      citeEl.className = "citations";
      data.sources.forEach(s => {
        const card = document.createElement("div");
        card.className = "citation-card";
        card.title = s.text_preview;
        card.innerHTML = `📄 ${s.source} · p.${s.page_number}<span class="score">${Math.round(s.score * 100)}%</span>`;
        citeEl.appendChild(card);
      });
      msgEl.appendChild(citeEl);
    }

  } catch (err) {
    typingEl.remove();
    appendMessage("assistant", `❌ Network error: ${err.message}`);
  } finally {
    sendBtn.disabled = false;
    queryInput.focus();
  }
}

// =============================================
//  HELPERS
// =============================================
function appendMessage(role, text, isTyping = false) {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;

  const bubble = document.createElement("div");
  bubble.className = "bubble" + (isTyping ? " typing" : "");
  bubble.textContent = text;

  wrapper.appendChild(bubble);
  messagesEl.appendChild(wrapper);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return wrapper;
}

// =============================================
//  INIT
// =============================================
loadDocuments();
