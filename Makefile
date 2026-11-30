MODEL ?= qwen/qwen3.8-27b
ENV_FILE ?= $(CURDIR)/.env
RC ?= $(HOME)/.$(notdir $(shell echo $$SHELL))rc
FRIDAY_ALIAS = alias friday='uv run --project $(CURDIR) --env-file $(ENV_FILE) friday'

install:
	uv sync
	make banner
	@$(MAKE) --no-print-directory keys alias voice

keys:
	@test -f $(ENV_FILE) || cp .env.example $(ENV_FILE)
	@chmod 600 $(ENV_FILE)
	@echo "Cles API (vide = garder l'actuelle, plusieurs cles separees par des virgules)"
	@for var in $$(grep -o '^[A-Z_]*_API_KEY' .env.example); do \
		printf '%s: ' "$$var"; \
		stty -echo 2>/dev/null; read -r value; stty echo 2>/dev/null; echo; \
		if [ -n "$$value" ]; then \
			grep -v "^$$var=" $(ENV_FILE) > $(ENV_FILE).tmp; \
			echo "$$var=$$value" >> $(ENV_FILE).tmp; \
			cat $(ENV_FILE).tmp > $(ENV_FILE); \
			rm -f $(ENV_FILE).tmp; \
		fi; \
	done
	@echo "Cles enregistrees dans $(ENV_FILE)"

# Only the keys still empty in .env (a provider added since `make keys`).
keys-new:
	@test -f $(ENV_FILE) || cp .env.example $(ENV_FILE)
	@chmod 600 $(ENV_FILE)
	@echo "Nouvelles cles API (vide = passer, plusieurs cles separees par des virgules)"
	@for var in $$(grep -o '^[A-Z_]*_API_KEY' .env.example); do \
		if grep -q "^$$var=." $(ENV_FILE); then continue; fi; \
		printf '%s: ' "$$var"; \
		stty -echo 2>/dev/null; read -r value; stty echo 2>/dev/null; echo; \
		if [ -n "$$value" ]; then \
			grep -v "^$$var=" $(ENV_FILE) > $(ENV_FILE).tmp; \
			echo "$$var=$$value" >> $(ENV_FILE).tmp; \
			cat $(ENV_FILE).tmp > $(ENV_FILE); \
			rm -f $(ENV_FILE).tmp; \
		fi; \
	done
	@echo "Cles enregistrees dans $(ENV_FILE)"

alias:
	@touch $(RC)
	@grep -vE '^alias (openloi|freecode|jarvis|alia|friday)=' $(RC) > $(RC).tmp || true
	@cat $(RC).tmp > $(RC) && rm -f $(RC).tmp
	@echo "$(FRIDAY_ALIAS)" >> $(RC)
	@echo "Alias friday ajoute a $(RC) : lance 'source $(RC)' ou ouvre un nouveau terminal."

# French voices reading the answers, named in src/speech.py: Piper
# everywhere (about 75 MB), Kokoro (about 330 MB) and XTTS (about 2 GB,
# non-commercial) on Apple Silicon; and Whisper, transcribing /talk (src/listen.py, about
# 500 MB). friday downloads them itself otherwise, on first use.
voice:
	@uv run python -c "from src import listen, speech; \
		speech.download_voices(); listen.download_model()"


# The models of models.json, run on this machine by Ollama: friday then
# works offline. A name ending in -8k is its base model with an 8192-token
# context: Ollama's default (4096) cuts friday's prompt, and each doubling
# costs about 0.8 GB of memory more.
local:
	@command -v ollama >/dev/null || brew install ollama
	@brew services start ollama >/dev/null 2>&1 || true
	@for model in $$(python3 -c "import json; \
		print(' '.join(json.load(open('models.json'))['models']['local']))"); do \
		base=$${model%-8k}; \
		ollama pull $$base || exit 1; \
		if [ "$$base" != "$$model" ]; then \
			printf 'FROM %s\nPARAMETER num_ctx 8192\n' $$base > .Modelfile; \
			ollama create $$model -f .Modelfile >/dev/null || exit 1; \
			echo "$$model cree (contexte 8192)"; \
		fi; \
	done; rm -f .Modelfile

banner:
	@printf '\033[1;38;5;118m%s\033[0m\n' '███████╗ ██████╗  ██╗ ██████╗   █████╗  ██╗   ██╗'
	@printf '\033[1;38;5;82m%s\033[0m\n' '██╔════╝ ██╔══██╗ ██║ ██╔══██╗ ██╔══██╗ ╚██╗ ██╔╝'
	@printf '\033[1;38;5;46m%s\033[0m\n' '█████╗   ██████╔╝ ██║ ██║  ██║ ███████║  ╚████╔╝'
	@printf '\033[1;38;5;40m%s\033[0m\n' '██╔══╝   ██╔══██╗ ██║ ██║  ██║ ██╔══██║   ╚██╔╝'
	@printf '\033[1;38;5;34m%s\033[0m\n' '██║      ██║  ██║ ██║ ██████╔╝ ██║  ██║    ██║'
	@printf '\033[1;38;5;28m%s\033[0m\n' '╚═╝      ╚═╝  ╚═╝ ╚═╝ ╚═════╝  ╚═╝  ╚═╝    ╚═╝'


# The VS Code extension (vscode/), packaged and installed; vsce needs
# Node 20 or later.
.PHONY: vscode
vscode:
	@node -e 'process.exit(+process.versions.node.split(".")[0] < 20)' \
		|| { echo "Node 20 ou plus requis pour vsce (node $$(node -v))"; exit 1; }
	cd vscode && npx --yes @vscode/vsce package --allow-missing-repository \
		--skip-license --out friday.vsix
	code --install-extension vscode/friday.vsix

chat:
	uv run python -m agent_chat $(if $(MODEL),--model-name $(MODEL))

clean: 
	find . -type d -name "__pycache__" -exec rm -rf {} +

fclean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	echo "GROQ_API_KEY=" > .env.example
	echo "GEMINI_API_KEY=" >> .env.example
	echo "MISTRAL_API_KEY=" >> .env.example
	echo "NVIDIA_API_KEY=" >> .env.example
	echo "OLLAMA_API_KEY=" >> .env.example
	echo "OPENROUTER_API_KEY=" >> .env.example
	rm -rf .venv
	rm -f .env


lint:
	uv run flake8 --extend-exclude .venv .
	uv run mypy .
