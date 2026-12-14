"""High-level receiver and model owner API. No implicit source downloads."""

from dataclasses import dataclass
from pathlib import Path
import argparse
import json
from . import bundle, hub


@dataclass(frozen=True)
class Model:
    path: Path
    stage: str
    downloaded_bytes: int
    sha256: str

    def ask(self, prompt, *, low_memory=False):
        """One local chat turn via Ollama. Never resolves an online model name."""
        from .studio import chat, register

        hub.need(
            isinstance(prompt, str) and 0 < len(prompt.strip()) <= 4000,
            "Use 1 to 4000 characters",
        )
        hub.need(hub.g.digest(self.path) == self.sha256, "Local model changed")
        name = register(self.path)
        return chat(name, [{"role": "user", "content": prompt}], low_memory=low_memory)[
            "message"
        ]["content"]


    generate = ask


class Client:
    """A receiver bound to a pinned prepared catalog and a local cache directory."""

    prepare = staticmethod(bundle.auto)

    def __init__(self, catalog, *, cache=None):
        from .ggorigin import connection

        connection(catalog)
        self.catalog = catalog
        self.cache = (
            Path(cache).expanduser()
            if cache
            else Path.home() / ".cache" / "bitloom" / "studio"
        )

    @staticmethod
    def variants(repo, *, revision=None):
        return bundle.candidates(hub.discover(repo, revision))

    def models(self, *, max_bytes=None):
        return hub.catalog(self.catalog, self.cache, max_bytes)[0]

    def plan(
        self,
        repo,
        *,
        exact=False,
        max_bytes=None,
        file=None,
        revision=None,
        profile="standard",
    ):
        return hub.pull(
            self.catalog,
            repo,
            self.cache,
            plan=True,
            exact=exact,
            max_bytes=max_bytes,
            file=file,
            revision=revision,
            profile=profile,
        )

    def pull(
        self,
        repo,
        *,
        exact=False,
        max_bytes=None,
        file=None,
        revision=None,
        profile="standard",
    ):
        result = hub.pull(
            self.catalog,
            repo,
            self.cache,
            exact=exact,
            max_bytes=max_bytes,
            file=file,
            revision=revision,
            profile=profile,
        )
        path = Path(result["path"])
        return Model(
            path, "exact" if exact else "preview", result["total_bytes"], path.stem
        )


def command(argv):
    p = argparse.ArgumentParser(prog="bitloom " + argv[0])
    verb = argv[0]
    p.add_argument("repo")
    p.add_argument("--revision")
    if verb != "variants":
        p.add_argument("--file")
    if verb == "prepare":
        p.add_argument("--registry", type=Path, required=True)
        p.add_argument("--quant")
        p.add_argument("--selection-sha256")
        p.add_argument(
            "--max-source-bytes",
            type=int,
            required=True,
            help="Owner only. Reads the entire selected model at most once per fresh build.",
        )
        p.add_argument("--compact", action="store_true", help="Experimental Q4_K split")
    elif verb != "variants":
        p.add_argument("--catalog", required=True)
        p.add_argument("--cache")
        p.add_argument("--profile", default="standard", choices=["standard", "compact"])
        p.add_argument(
            "--max-bytes",
            type=int,
            default=0 if verb == "ask" else None,
            help="Response-body limit. Ask defaults to cache only.",
        )
        p.add_argument("--exact", action="store_true")
        if verb == "ask":
            p.add_argument("prompt")
            p.add_argument("--low-memory", action="store_true")
    args = vars(p.parse_args(argv[1:]))
    try:
        if verb == "variants":
            result = Client.variants(**args)
        elif verb == "prepare":
            result = Client.prepare(**args)
        else:
            c = Client(args.pop("catalog"), cache=args.pop("cache"))
            if verb == "plan":
                result = c.plan(**args)
            else:
                prompt = args.pop("prompt", None)
                low = args.pop("low_memory", False)
                m = c.pull(**args)
                result = vars(m).copy()
                if prompt is not None:
                    result["answer"] = m.ask(prompt, low_memory=low)
        print(json.dumps(result, indent=2, default=str))
    except (ValueError, RuntimeError, OSError, KeyError, TypeError, ImportError) as e:
        p.error(str(e))
