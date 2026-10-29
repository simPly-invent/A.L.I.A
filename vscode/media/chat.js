// The chat panel: shows what `friday --stdio` sends (see extension.js) and
// sends back the user's messages and approvals.
(function () {
  const vscode = acquireVsCodeApi();
  const messages = document.getElementById("messages");
  const status = document.getElementById("status");
  const input = document.getElementById("input");
  const stop = document.getElementById("stop");
  const approval = document.getElementById("approval");
  const approvalCode = document.getElementById("approval-code");
  const approvalNote = document.getElementById("approval-note");
  // The answer being streamed, replaced by the final text at the end.
  let streaming = null;

  function add(className, text) {
    const div = document.createElement("div");
    div.className = className;
    if (text !== undefined) {
      div.textContent = text;
    }
    messages.appendChild(div);
    div.scrollIntoView({ block: "end" });
    return div;
  }

  // Code blocks in <pre>, the rest as text with its line breaks.
  function renderAnswer(div, text) {
    div.textContent = "";
    text.split(/^```[^\n]*\n?/m).forEach((part, index) => {
      const node = document.createElement(index % 2 ? "pre" : "div");
      node.textContent = index % 2 ? part.replace(/\n$/, "") : part.trim();
      if (node.textContent) {
        div.appendChild(node);
      }
    });
  }

  function setBusy(busy) {
    stop.hidden = !busy;
    status.textContent = busy ? "friday reflechit..." : status.dataset.idle || "";
  }

  function step(data) {
    const details = add("step");
    const summary = document.createElement("summary");
    const first = (data.code || "").split("\n").find((line) => line.trim()) || "etape";
    summary.textContent = `etape ${data.step} : ${first}`;
    const code = document.createElement("pre");
    code.textContent = data.code || "";
    const observation = document.createElement("pre");
    observation.className = "observation";
    observation.textContent = data.observation || "";
    const box = document.createElement("details");
    box.append(summary, code, observation);
    details.appendChild(box);
  }

  window.addEventListener("message", ({ data }) => {
    switch (data.type) {
      case "starting":
        status.dataset.idle = "demarrage d'friday...";
        setBusy(false);
        break;
      case "ready":
        status.dataset.idle = `${data.model} | mode ${data.mode}`;
        setBusy(false);
        if (!messages.childElementCount) {
          add("answer", data.greeting);
        }
        break;
      case "delta":
        if (data.text === null) {
          streaming?.remove();
          streaming = null;
        } else {
          streaming = streaming || add("answer");
          streaming.textContent += data.text;
          streaming.scrollIntoView({ block: "end" });
        }
        break;
      case "answer": {
        const div = streaming || add("answer");
        streaming = null;
        renderAnswer(div, data.text);
        div.classList.toggle("failed", data.failed);
        status.dataset.idle = `${data.model}`;
        setBusy(false);
        break;
      }
      case "event":
        if (data.kind === "step") {
          step(data);
        } else if (data.kind === "check") {
          add("notice", `verification ${data.check}/${data.total} : le resultat correspond-il a la demande ?`);
        } else if (data.kind === "error") {
          add("error", data.text);
        } else if (data.text) {
          add("notice", data.text);
        }
        break;
      case "approve":
        approvalCode.textContent = data.code;
        approval.hidden = false;
        approvalNote.value = "";
        approval.scrollIntoView({ block: "end" });
        break;
      case "info":
        if (data.text) {
          add("info", data.text);
        }
        break;
      case "busy":
        add("notice", "un tour est deja en cours (Stop pour l'interrompre)");
        break;
      case "error":
        add("error", data.text);
        break;
      case "exited": {
        setBusy(false);
        status.dataset.idle = "friday arrete";
        status.textContent = status.dataset.idle;
        const div = add("error", `friday s'est arrete (code ${data.code}). `);
        const restart = document.createElement("a");
        restart.textContent = "Relancer";
        restart.onclick = () => vscode.postMessage({ type: "restart" });
        const log = document.createElement("a");
        log.textContent = "Voir le journal";
        log.onclick = () => vscode.postMessage({ type: "log" });
        div.append(restart, " · ", log);
        break;
      }
      case "cleared":
        messages.textContent = "";
        break;
    }
  });

  function submit() {
    const text = input.value.trim();
    if (!text) {
      return;
    }
    add("user", text);
    input.value = "";
    vscode.postMessage({ type: "message", text });
    if (!text.startsWith("/")) {
      setBusy(true);
    }
  }

  function reply(text) {
    approval.hidden = true;
    vscode.postMessage({ type: "approve", reply: text });
  }

  document.getElementById("prompt").addEventListener("submit", (event) => {
    event.preventDefault();
    submit();
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      submit();
    }
  });
  stop.addEventListener("click", () => {
    approval.hidden = true;
    vscode.postMessage({ type: "interrupt" });
  });
  approval.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => reply(button.dataset.reply));
  });
  approvalNote.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && approvalNote.value.trim()) {
      reply(approvalNote.value.trim());
    }
  });
})();
