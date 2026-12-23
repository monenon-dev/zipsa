// 집사 채팅 화면 동작: 메시지 전송, 답변과 도구 호출 배지 표시.
// 화면 구조와 클래스명은 index.html 상단 주석 참고. 스타일은 styles.css에만 둔다.

const AVATAR_SRC = "avatar.png";
const PENDING_TEXT = "알아보고 있습니다...";
const ERROR_TEXT = "요청을 처리하지 못했습니다. 잠시 후 다시 시도해 주세요.";

const messagesEl = document.getElementById("messages");
const formEl = document.getElementById("chat-form");
const inputEl = document.getElementById("chat-input");
const sendEl = document.getElementById("chat-send");

// 탭을 닫기 전까지 같은 대화를 이어 가도록 세션 id를 sessionStorage에 보관한다.
function getSessionId() {
  let id = null;
  try {
    id = sessionStorage.getItem("zipsa-session-id");
  } catch (e) {}
  if (!id) {
    id = crypto.randomUUID();
    try {
      sessionStorage.setItem("zipsa-session-id", id);
    } catch (e) {}
  }
  return id;
}

const sessionId = getSessionId();

function addMessage(kind, text, toolCalls = []) {
  const li = document.createElement("li");
  li.className = `message message--${kind}`;

  // 집사 답변과 답변 대기 표시에만 아바타를 붙인다. 크기는 styles.css에서 정한다.
  if (kind === "agent" || kind === "pending") {
    const avatar = document.createElement("img");
    avatar.className = "message__avatar";
    avatar.src = AVATAR_SRC;
    avatar.alt = "";
    avatar.width = 40;
    avatar.height = 40;
    li.appendChild(avatar);
  }

  // 테두리와 배경은 말풍선에만 두어 아바타가 말풍선 밖에 보이게 한다.
  const bubble = document.createElement("div");
  bubble.className = "message__bubble";

  if (toolCalls.length > 0) {
    const tools = document.createElement("div");
    tools.className = "message__tools";
    for (const call of toolCalls) {
      const badge = document.createElement("span");
      badge.className = call.is_error ? "tool-badge tool-badge--error" : "tool-badge";
      badge.textContent = `${call.name} · ${call.ms}ms`;
      badge.title = JSON.stringify(call.input);
      tools.appendChild(badge);
    }
    bubble.appendChild(tools);
  }

  const p = document.createElement("p");
  p.className = "message__text";
  p.textContent = text;
  bubble.appendChild(p);
  li.appendChild(bubble);

  messagesEl.appendChild(li);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return li;
}

async function sendMessage(text) {
  addMessage("user", text);
  const pending = addMessage("pending", PENDING_TEXT);
  sendEl.disabled = true;

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: text }),
    });
    const data = await response.json();
    pending.remove();
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : ERROR_TEXT;
      addMessage("error", detail);
      return;
    }
    addMessage("agent", data.reply, data.tool_calls);
  } catch (e) {
    pending.remove();
    addMessage("error", ERROR_TEXT);
  } finally {
    sendEl.disabled = false;
    inputEl.focus();
  }
}

formEl.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = inputEl.value.trim();
  if (!text || sendEl.disabled) return;
  inputEl.value = "";
  sendMessage(text);
});

// Enter는 전송, Shift+Enter는 줄바꿈. 한글 조합 중 Enter는 무시한다.
inputEl.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    formEl.requestSubmit();
  }
});
