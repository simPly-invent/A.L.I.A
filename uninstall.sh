#!/bin/sh
# Desinstalle friday : sh uninstall.sh
# (ou : curl -fsSL https://raw.githubusercontent.com/simPly-invent/A.L.I.A/main/uninstall.sh | sh)
# La commande et l'alias sont toujours retires ; le reste (installation,
# historique, voix, modeles) apres confirmation. --yes retire tout sans
# demander. Le depot ou tu developpes n'est jamais touche.
set -eu

DIR="${FRIDAY_DIR:-$HOME/.friday}"
BIN_DIR="$HOME/.local/bin"
DATA="$HOME/.local/share/friday"
CACHE="$HOME/.cache/friday"
CONFIG="${XDG_CONFIG_HOME:-$HOME/.config}/friday"
MODELS="${HF_HOME:-$HOME/.cache/huggingface}/hub"

YES=0
[ "${1:-}" = "--yes" ] && YES=1
TTY=0
{ : </dev/tty; } 2>/dev/null && TTY=1

# ask "question" : vrai si l'utilisateur accepte (ou --yes) ; faux sans
# terminal, pour ne jamais supprimer de donnees sans reponse.
ask() {
	[ "$YES" = 1 ] && return 0
	[ "$TTY" = 1 ] || return 1
	printf '%s [o/N] ' "$1" >/dev/tty
	read -r answer </dev/tty || answer=""
	case "$answer" in o|O|oui|y|Y|yes) return 0 ;; esac
	return 1
}

any_exists() {
	for path in "$@"; do
		[ -e "$path" ] && return 0
	done
	return 1
}

remove() {
	for path in "$@"; do
		[ -e "$path" ] || continue
		rm -rf "$path"
		echo "supprime : $path"
	done
}

# La commande, si c'est bien celle que install.sh a ecrite.
for name in friday alia jarvis; do
	if [ -f "$BIN_DIR/$name" ] && grep -q "uv run" "$BIN_DIR/$name"; then
		remove "$BIN_DIR/$name"
	fi
done

# L'alias de `make alias`, dans les fichiers du shell (copie en .bak).
for rc in "$HOME/.zshrc" "$HOME/.bashrc"; do
	if [ -f "$rc" ] && grep -qE '^alias (friday|alia|jarvis)=' "$rc"; then
		cp "$rc" "$rc.bak"
		grep -vE '^alias (friday|alia|jarvis)=' "$rc.bak" > "$rc" || true
		echo "alias retire de $rc (copie : $rc.bak)"
	fi
done

for install in "$DIR" "$HOME/.jarvis"; do
	if [ -d "$install/.git" ] && ask "Supprimer l'installation $install (avec son .env et tes cles API) ?"; then
		remove "$install"
	fi
done

if [ -d "$DATA" ] && ask "Supprimer l'historique des conversations ($DATA) ?"; then
	remove "$DATA"
fi
if [ -d "$CACHE" ] && ask "Supprimer la voix Piper ($CACHE) ?"; then
	remove "$CACHE"
fi
if [ -d "$CONFIG" ] && ask "Supprimer la liste des commandes autorisees ($CONFIG) ?"; then
	remove "$CONFIG"
fi
if any_exists "$MODELS"/models--tts-hub--XTTS-v2 "$MODELS"/models--Systran--faster-whisper-* \
		&& ask "Supprimer les modeles de la voix et de l'ecoute (XTTS ~2 Go, Whisper ~500 Mo) ?"; then
	remove "$MODELS"/models--tts-hub--XTTS-v2 "$MODELS"/models--Systran--faster-whisper-*
fi

echo "friday est desinstallee."
[ "$TTY" = 1 ] || [ "$YES" = 1 ] || echo "Sans terminal, les donnees sont gardees : relance avec --yes pour tout retirer."
