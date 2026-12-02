import subprocess


def main():
    result = subprocess.run(
        ["echo", "salut-vscode"], capture_output=True, text=True, check=False
    )
    print(result.stdout, end="")


if __name__ == "__main__":
    main()
