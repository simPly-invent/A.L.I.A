MODEL ?= qwen/qwen3.8-27b
ENV_FILE ?= $(CURDIR)/.env
PIPER_DIR ?= $(HOME)/.cache/jarvis/piper
PIPER_URL = https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/fr/fr_FR/upmc/medium/fr_FR-upmc-medium
RC ?= $(HOME)/.$(notdir $(shell echo $$SHELL))rc
JARVIS_ALIAS = alias jarvis='uv run --project $(CURDIR) --env-file $(ENV_FILE) jarvis'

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
	@grep -vE '^alias (openloi|freecode|jarvis)=' $(RC) > $(RC).tmp || true
	@cat $(RC).tmp > $(RC) && rm -f $(RC).tmp
	@echo "$(JARVIS_ALIAS)" >> $(RC)
	@echo "Alias jarvis ajoute a $(RC) : lance 'source $(RC)' ou ouvre un nouveau terminal."

# French voice reading the answers (src/speech.py), about 75 MB.
voice:
	@mkdir -p $(PIPER_DIR)
	@for ext in onnx onnx.json; do \
		test -s $(PIPER_DIR)/fr_FR-upmc-medium.$$ext || \
		curl -fL --progress-bar -o $(PIPER_DIR)/fr_FR-upmc-medium.$$ext \
			$(PIPER_URL).$$ext; \
	done
	@echo "Voix installee dans $(PIPER_DIR)"


banner:
	@printf '\033[1;38;5;118m%s\033[0m\n' '██████╗  ██████╗   ██████╗       ██╗ ███████╗  ██████╗ ████████╗'
	@printf '\033[1;38;5;82m%s\033[0m\n' '██╔══██╗ ██╔══██╗ ██╔═══██╗      ██║ ██╔════╝ ██╔════╝ ╚══██╔══╝'
	@printf '\033[1;38;5;46m%s\033[0m\n' '██████╔╝ ██████╔╝ ██║   ██║      ██║ █████╗   ██║         ██║'
	@printf '\033[1;38;5;40m%s\033[0m\n' '██╔═══╝  ██╔══██╗ ██║   ██║ ██   ██║ ██╔══╝   ██║         ██║'
	@printf '\033[1;38;5;34m%s\033[0m\n' '██║      ██║  ██║ ╚██████╔╝ ╚█████╔╝ ███████╗ ╚██████╗    ██║'
	@printf '\033[1;38;5;28m%s\033[0m\n' '╚═╝      ╚═╝  ╚═╝  ╚═════╝   ╚════╝  ╚══════╝  ╚═════╝    ╚═╝'
	@printf '\033[1;38;5;118m%s\033[0m\n' '     ██╗  █████╗  ██████╗  ██╗   ██╗ ██╗ ███████╗'
	@printf '\033[1;38;5;82m%s\033[0m\n' '     ██║ ██╔══██╗ ██╔══██╗ ██║   ██║ ██║ ██╔════╝'
	@printf '\033[1;38;5;46m%s\033[0m\n' '     ██║ ███████║ ██████╔╝ ██║   ██║ ██║ ███████╗'
	@printf '\033[1;38;5;40m%s\033[0m\n' '██   ██║ ██╔══██║ ██╔══██╗ ╚██╗ ██╔╝ ██║ ╚════██║'
	@printf '\033[1;38;5;34m%s\033[0m\n' '╚█████╔╝ ██║  ██║ ██║  ██║  ╚████╔╝  ██║ ███████║'
	@printf '\033[1;38;5;28m%s\033[0m\n' ' ╚════╝  ╚═╝  ╚═╝ ╚═╝  ╚═╝   ╚═══╝   ╚═╝ ╚══════╝'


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
