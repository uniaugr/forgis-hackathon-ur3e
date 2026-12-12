"""Download completed Forgis episodes from Google Cloud Storage."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit


REPO_ROOT = Path(__file__).resolve().parents[1]


def episode_url(value: str) -> tuple[str, str]:
    url = urlsplit(value)
    prefix = url.path.strip("/")
    parts = prefix.split("/")
    if (url.scheme != "gs" or not url.netloc or url.query or url.fragment
            or len(parts) < 2 or any(part in {"", ".", ".."} for part in parts)
            or "\\" in prefix or ":" in prefix):
        raise argparse.ArgumentTypeError("use an episode URL such as gs://BUCKET/CELL/EPISODE")
    return url.netloc, prefix


def download_episode(client, bucket: str, prefix: str, destination: Path) -> Path:
    episode = destination / prefix.rsplit("/", 1)[-1]
    if episode.exists():
        raise FileExistsError(f"Episode directory already exists: {episode}")

    prefix += "/"
    with TemporaryDirectory(dir=destination) as temporary:
        staged = Path(temporary) / "episode"
        staged.mkdir()
        for blob in client.list_blobs(bucket, prefix=prefix):
            if blob.name.endswith("/"):
                continue  # Cloud Storage may contain folder markers.
            relative = blob.name.removeprefix(prefix)
            parts = relative.split("/")
            if any(part in {"", ".", ".."} for part in parts) or "\\" in relative or ":" in relative:
                raise ValueError(f"Unsafe file path in episode: {relative!r}")
            target = staged.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(str(target))

        if not (staged / "episode.json").is_file() or not (staged / "bag" / "bag_0.mcap").is_file():
            raise ValueError(f"gs://{bucket}/{prefix} lacks episode.json or bag/bag_0.mcap.")
        staged.rename(episode)
    return episode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("urls", nargs="+", type=episode_url, metavar="gs://BUCKET/CELL/EPISODE")
    parser.add_argument("--key", type=Path,
                        help="Service-account key (defaults to team_key.json or gcloud_key.json in the repo root)")
    parser.add_argument("--output", type=Path, default=REPO_ROOT.parent / "episodes",
                        help="Destination directory (default: ../episodes relative to the repo root)")
    args = parser.parse_args(argv)

    key = args.key.expanduser() if args.key else REPO_ROOT / "team_key.json"
    if args.key is None and not key.is_file():
        key = REPO_ROOT / "gcloud_key.json"
    if not key.is_file():
        parser.error(f"Service-account key file not found: {key}")

    try:
        from google.api_core.exceptions import GoogleAPIError
        from google.auth.exceptions import GoogleAuthError
        from google.cloud import storage
    except ImportError:
        parser.error("Install the episodes extra with uv sync --extra episodes, or install google-cloud-storage.")

    destination = args.output.expanduser()
    try:
        client = storage.Client.from_service_account_json(str(key))
        destination.mkdir(parents=True, exist_ok=True)
        for bucket, prefix in args.urls:
            print(f"Downloaded {download_episode(client, bucket, prefix, destination)}")
    except (GoogleAPIError, GoogleAuthError, OSError, ValueError) as exc:
        print(f"Download error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
