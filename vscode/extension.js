// Friday in a VS Code side panel: starts `friday --stdio` on the workspace
// folder and relays its JSON lines to the webview (media/chat.js).
const vscode = require("vscode");
const { spawn } = require("child_process");
const path = require("path");
const readline = require("readline");

class ChatView {
  constructor(context) {
    this.context = context;
    this.view = null;
    this.process = null;
    this.output = vscode.window.createOutputChannel("Friday");
  }

  resolveWebviewView(view) {
    this.view = view;
    const media = vscode.Uri.joinPath(this.context.extensionUri, "media");
    view.webview.options = { enableScripts: true, localResourceRoots: [media] };
    view.webview.html = this.html(view.webview, media);
    view.webview.onDidReceiveMessage((message) => this.fromWebview(message));
    view.onDidDispose(() => this.stop());
    this.start();
  }

  // The command line: friday.command as is, or uv run on friday.projectPath.
  commandLine(root) {
    const config = vscode.workspace.getConfiguration("friday");
    const extra = [...config.get("args"), "--root", root];
    const command = config.get("command").trim();
    if (command) {
      return { shell: true, file: [command, ...extra.map(quote)].join(" "), args: [] };
    }
    const project = config.get("projectPath").trim();
    if (!project) {
      return null;
    }
    return {
      shell: false,
      file: "uv",
      args: ["run", "--project", project, "--env-file", path.join(project, ".env"),
             "friday", "--stdio", ...extra],
    };
  }

  start() {
    this.stop();
    const folder = vscode.workspace.workspaceFolders?.[0];
    if (!folder) {
      this.post({ type: "error", text: "Ouvre un dossier : Friday travaille sur le dossier du workspace." });
      return;
    }
    const root = folder.uri.fsPath;
    const line = this.commandLine(root);
    if (!line) {
      this.post({ type: "error", text: "Reglage friday.projectPath vide : indique le dossier du repo A.L.I.A." });
      vscode.commands.executeCommand("workbench.action.openSettings", "friday.projectPath");
      return;
    }
    this.output.appendLine(`$ ${line.file} ${line.args.join(" ")}`);
    const child = spawn(line.file, line.args, { cwd: root, shell: line.shell });
    this.process = child;
    this.post({ type: "starting" });
    readline.createInterface({ input: child.stdout }).on("line", (text) => {
      try {
        this.post(JSON.parse(text));
      } catch {
        this.output.appendLine(text);
      }
    });
    child.stderr.on("data", (data) => this.output.append(data.toString()));
    child.on("error", (error) => {
      this.post({ type: "error", text: `friday n'a pas demarre : ${error.message}` });
    });
    child.on("exit", (code) => {
      if (this.process === child) {
        this.process = null;
        this.post({ type: "exited", code });
      }
    });
  }

  stop() {
    if (this.process) {
      const child = this.process;
      this.process = null;
      child.stdin.end();
      setTimeout(() => child.kill(), 2000);
    }
  }

  send(message) {
    if (this.process) {
      this.process.stdin.write(JSON.stringify(message) + "\n");
    }
  }

  fromWebview(message) {
    if (message.type === "restart") {
      this.start();
    } else if (message.type === "log") {
      this.output.show(true);
    } else {
      this.send(message);
    }
  }

  post(message) {
    this.view?.webview.postMessage(message);
  }

  html(webview, media) {
    const nonce = Math.random().toString(36).slice(2) + Date.now().toString(36);
    const uri = (name) => webview.asWebviewUri(vscode.Uri.joinPath(media, name));
    return `<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${webview.cspSource}; script-src 'nonce-${nonce}';">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="${uri("chat.css")}">
</head>
<body>
<div id="status"></div>
<div id="messages"></div>
<div id="approval" hidden>
  <div class="label">Executer cette etape ?</div>
  <pre id="approval-code"></pre>
  <div class="buttons">
    <button data-reply="o">Oui</button>
    <button data-reply="t" class="secondary">Toujours</button>
    <button data-reply="n" class="secondary">Non</button>
  </div>
  <input id="approval-note" placeholder="ou une consigne, puis Entree">
</div>
<form id="prompt">
  <textarea id="input" rows="3" placeholder="Message ou /commande (Entree envoie, Maj+Entree nouvelle ligne)"></textarea>
  <div class="buttons">
    <button type="submit" id="send">Envoyer</button>
    <button type="button" id="stop" class="secondary" hidden>Stop</button>
  </div>
</form>
<script nonce="${nonce}" src="${uri("chat.js")}"></script>
</body>
</html>`;
  }
}

function quote(arg) {
  return /^[\w./:=@-]+$/.test(arg) ? arg : `'${arg.replace(/'/g, "'\\''")}'`;
}

function activate(context) {
  const chat = new ChatView(context);
  context.subscriptions.push(
    vscode.window.registerWebviewViewProvider("friday.chat", chat,
      { webviewOptions: { retainContextWhenHidden: true } }),
    vscode.commands.registerCommand("friday.restart", () => chat.start()),
    vscode.commands.registerCommand("friday.clear", () => {
      chat.send({ type: "message", text: "/clear" });
      chat.post({ type: "cleared" });
    }),
    { dispose: () => chat.stop() },
    chat.output,
  );
}

function deactivate() {}

module.exports = { activate, deactivate };
