"""Space-free Streamlit Community Cloud entrypoint for Item Studio.

The editable application remains in ``item dev``. Keeping this entrypoint and
its minimal requirements file in a path without spaces avoids installer command
quoting issues while reusing the hosted isolation and settings configuration.
"""
from pathlib import Path
import sys


APPLICATION_DIRECTORY = Path(__file__).resolve().parents[2] / "item dev"
HOSTED_ENTRYPOINT = APPLICATION_DIRECTORY / "cloud_entry.py"


def main():
    if not HOSTED_ENTRYPOINT.is_file():
        raise FileNotFoundError("The Item Studio application folder is missing its hosted entrypoint.")
    application_path = str(APPLICATION_DIRECTORY)
    if application_path not in sys.path:
        sys.path.insert(0, application_path)
    # Expose the hosted entry as an import to Streamlit's module watcher.
    from cloud_entry import main as run_hosted
    run_hosted()


if __name__ == "__main__":
    main()
