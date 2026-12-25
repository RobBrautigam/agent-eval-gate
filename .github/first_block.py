"""Type the README's first block into a new shell, line by line, as a reader would.

Fails at the first line that does not end the way the README says, or when a command prints
something other than the output the README shows. `--this-copy` hands the clone line this folder in
place of GitHub, so a pull request is tried before it is merged.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CLONE_URL = "https://github.com/RobBrautigam/agent-eval-gate"
# The README says these two exit 1 on the example, on purpose.
EXITS_1 = ("agent-eval-gate gate ", "agent-eval-gate prove ")


def fenced(text: str) -> list[str]:
    """The code blocks that name no language: the commands and the output they print."""
    blocks = re.findall(r"^```(\w*)\n(.*?)^```$", text, re.M | re.S)
    return [body for language, body in blocks if not language]


def main() -> int:
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    top, rest = readme.split("\n## Quick start", 1)
    commands, *shown = fenced(rest.split("\n## Your own agent", 1)[0])
    shown += fenced(top)
    lines = [line for line in commands.splitlines() if line.strip()]

    env = os.environ.copy()
    if "--this-copy" in sys.argv:
        env.update(
            GIT_CONFIG_COUNT="1",
            GIT_CONFIG_KEY_0=f"url.{REPO.as_posix()}.insteadOf",
            GIT_CONFIG_VALUE_0=CLONE_URL,
        )
    # Interactive (-i), as for a person: only then does a Mac's zsh read a note typed after a
    # command as part of that command.
    name, *flags = ["zsh", "-i"] if sys.platform == "darwin" else ["bash", "--noediting", "-i"]
    typed = "unset HISTFILE\n" + "".join(f'{line}\necho "[exit $?]"\n' for line in lines)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        output = subprocess.run(
            [shutil.which(name), *flags],
            input=typed.encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=folder,
            env=env,
        ).stdout.decode("utf-8", "replace").replace("\r\n", "\n")

    parts = re.split(r"\[exit (\d+)\]", output)
    for number, line in enumerate(lines):
        if 2 * number + 1 >= len(parts):
            print(f"::error::the shell ended before this line: {line}")
            return 1
        said, code = parts[2 * number], int(parts[2 * number + 1])
        print(f"\n> {line}\n{said.strip()}\n[exit {code}]", flush=True)
        if code != line.startswith(EXITS_1):
            print(f"::error::a reader stops at this line (exit {code}): {line}")
            return 1
    for block in shown:
        if block not in output:
            print(f"::error::the README shows output the commands did not print:\n{block}")
            return 1
    print(f"\n{len(lines)} lines typed, and the {len(shown)} outputs the README shows were printed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
