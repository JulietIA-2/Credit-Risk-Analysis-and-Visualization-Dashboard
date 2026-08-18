"""Downloads model/data files from Google Drive on first run if they
aren't already present locally. Used for cloud deployment (Streamlit
Community Cloud), where large files can't be committed to the GitHub
repo the app deploys from. For local development, this does nothing —
if the file already exists (placed there manually per the README), it's
used as-is and no download happens."""

import os
import streamlit as st


def ensure_file(local_path: str, secret_key: str) -> bool:
    """Returns True if the file exists at local_path afterward (either
    already did, or was successfully downloaded), False otherwise."""
    if os.path.exists(local_path):
        return True

    file_id = None
    try:
        file_id = st.secrets.get("drive_files", {}).get(secret_key)
    except Exception:
        pass  # no secrets configured at all — expected for local dev

    if not file_id:
        return False

    try:
        import gdown
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        gdown.download(id=file_id, output=local_path, quiet=True)
    except Exception as e:
        st.error(f"Failed to download {os.path.basename(local_path)} from Google Drive: {e}")
        return False

    return os.path.exists(local_path)
