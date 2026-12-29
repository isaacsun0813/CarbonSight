"""Find the S3 data a SkyPilot task reads. No I/O."""

import re
import shlex
from collections.abc import Iterator, Sequence

_S3_PATH = re.compile(r"s3://[^\s'\",;|&<>()\[\]]+")
_VARIABLE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")
# Options of ``aws s3 cp|sync|mv`` whose value is a separate word.
_OPTIONS_WITH_VALUE = {
    "--acl", "--cache-control", "--content-type", "--endpoint-url", "--exclude", "--include",
    "--metadata", "--profile", "--region", "--source-region", "--sse", "--sse-kms-key-id",
    "--storage-class",
}


def s3_paths(task: dict, extra_paths: Sequence[str] = ()) -> list[str]:
    """The S3 paths in ``file_mounts``, ``setup`` and ``run``, without any inside another."""
    envs = {name: str(value) for name, value in (task.get("envs") or {}).items() if value is not None}

    def fill(text: str) -> str:
        return _VARIABLE.sub(lambda m: envs.get(m[1] or m[2], m[0]), text)

    texts = list(extra_paths)
    for mount in (task.get("file_mounts") or {}).values():
        source = mount.get("source") if isinstance(mount, dict) else mount
        texts += [fill(s) for s in (source if isinstance(source, list) else [source]) if isinstance(s, str)]
    for key in ("setup", "run"):
        if isinstance(script := task.get(key), str):
            texts += _words_read(fill(script))

    paths = dict.fromkeys(
        path for text in texts for match in _S3_PATH.findall(text) if (path := _literal_part(match))
    )
    return [
        path for path in paths
        if not any(
            other != path and path.startswith(f"{other.rstrip('/')}/") for other in paths
        )
    ]


def _literal_part(path: str) -> str | None:
    """``path`` up to the folder before any glob or unfilled variable; None without a bucket."""
    path = path.rstrip(".:")
    literal = re.split(r"[*{$]", path, maxsplit=1)[0]
    if literal != path:
        literal = literal[: literal.rfind("/") + 1]
    return literal if literal.removeprefix("s3://").strip("/") else None


def _words_read(script: str) -> Iterator[str]:
    """The script's words, without the destinations of ``aws s3 cp|sync|mv``."""
    for line in script.replace("\\\n", " ").splitlines():
        lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        try:
            words = list(lexer)
        except ValueError:  # an unclosed quote, such as in code spread over several lines
            words = line.split()
        command: list[str] = []
        for word in [*words, ";"]:
            if word and set(word) <= set(";&|"):
                yield from _without_destination(command)
                command = []
            else:
                command.append(word)


def _without_destination(command: list[str]) -> list[str]:
    for index in range(len(command) - 2):
        if command[index:index + 2] == ["aws", "s3"] and command[index + 2] in ("cp", "sync", "mv"):
            positionals = [
                position for position in range(index + 3, len(command))
                if not command[position].startswith("-")
                and command[position - 1] not in _OPTIONS_WITH_VALUE
            ]
            if len(positionals) >= 2:
                return command[:positionals[1]] + command[positionals[1] + 1:]
    return command
