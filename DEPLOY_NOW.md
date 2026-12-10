# Deploy the SurfaceGuard AI prototype now

This repository currently has no trained `.pt` checkpoints in `models/`. The Streamlit app is therefore an interface/visual-preview prototype, not trained model inference. Do not describe its highlighted regions as validated AI detections.

## Fastest path
1. Create a public GitHub repository named `surfaceguard-ai`.
2. On GitHub, choose **Add file → Upload files** and upload the contents of this folder (including `deployment/`, `notebooks/`, `README.md`, `.gitignore`, etc.). Do not upload private datasets or secrets.
3. Commit the files to the `main` branch.
4. Open https://share.streamlit.io/ and sign in with GitHub.
5. Click **Create app** and choose the `surfaceguard-ai` repository, branch `main`, and main file path `deployment/app.py`.
6. Click **Deploy** and wait for the app URL.

The Streamlit app installs dependencies from `deployment/requirements.txt`. The root `requirements.txt` is not used for this app.

## To enable actual trained inference later
Export the trained checkpoints and the real validation-tuned thresholds JSON from the completed Kaggle run. Add the `.pt` files under `models/`, and update `app.py` to reproduce the exact selected ensemble architectures and preprocessing from the notebook. The placeholder `thresholds.json` in `deployment/` is not a set of tuned values.
