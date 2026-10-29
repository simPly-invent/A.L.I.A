#!/bin/sh
# Installe friday : curl -fsSL https://raw.githubusercontent.com/simPly-invent/A.L.I.A/main/install.sh | sh
# Relancer la meme commande met a jour l'installation.
set -eu

REPO="${FRIDAY_REPO:-https://github.com/simPly-invent/A.L.I.A.git}"
BRANCH="${FRIDAY_BRANCH:-main}"
DIR="${FRIDAY_DIR:-$HOME/.friday}"
BIN_DIR="$HOME/.local/bin"

command -v curl -LsSf https://astral.sh/uv/install.sh | sh   
command -v git >/dev/null 2>&1 || { echo "git est requis." >&2; exit 1; }

if ! command -v uv >/dev/null 2>&1; then
	echo "Installation de uv..."
	curl -LsSf https://astral.sh/uv/install.sh | sh
	export PATH="$HOME/.local/bin:$PATH"
fi

if [ -d "$DIR/.git" ]; then
	echo "Mise a jour de $DIR..."
	git -C "$DIR" fetch --quiet origin "$BRANCH"
	git -C "$DIR" checkout --quiet "$BRANCH"
	git -C "$DIR" pull --quiet --ff-only origin "$BRANCH"
else
	echo "Clonage dans $DIR..."
	git clone --quiet --branch "$BRANCH" "$REPO" "$DIR"
fi

(cd "$DIR" && uv sync --quiet)

ENV_FILE="$DIR/.env"
test -f "$ENV_FILE" || cp "$DIR/.env.example" "$ENV_FILE"
chmod 600 "$ENV_FILE"

# Le script est lu sur stdin (curl | sh) : les cles se saisissent sur le terminal.
if { : </dev/tty; } 2>/dev/null; then
	echo "Cles API (vide = garder l'actuelle, plusieurs cles separees par des virgules)"
	for var in $(grep -o '^[A-Z_]*_API_KEY' "$DIR/.env.example"); do
		printf '%s: ' "$var" >/dev/tty
		stty -echo </dev/tty 2>/dev/null || true
		read -r value </dev/tty || value=""
		stty echo </dev/tty 2>/dev/null || true
		echo >/dev/tty
		if [ -n "$value" ]; then
			grep -v "^$var=" "$ENV_FILE" > "$ENV_FILE.tmp" || true
			echo "$var=$value" >> "$ENV_FILE.tmp"
			cat "$ENV_FILE.tmp" > "$ENV_FILE"
			rm -f "$ENV_FILE.tmp"
		fi
	done
else
	echo "Pas de terminal : renseigne tes cles dans $ENV_FILE"
fi

mkdir -p "$BIN_DIR"
cat > "$BIN_DIR/friday" <<EOF
#!/bin/sh
exec uv run --quiet --project "$DIR" --env-file "$ENV_FILE" friday "\$@"
EOF
chmod +x "$BIN_DIR/friday"

echo "friday installe dans $BIN_DIR/friday"
case ":$PATH:" in
	*":$BIN_DIR:"*) ;;
	*) echo "Ajoute $BIN_DIR a ton PATH : echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.zshrc" ;;
esac
