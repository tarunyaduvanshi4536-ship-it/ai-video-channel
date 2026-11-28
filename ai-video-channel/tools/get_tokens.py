"""Run ONCE on your own computer.
Needs client_secret.json (OAuth client of type Desktop) in the same folder.
Creates drive_token.json and youtube_token.json. Paste their contents into GitHub Secrets.
"""
from google_auth_oauthlib.flow import InstalledAppFlow

JOBS = {
    "drive_token.json": ["https://www.googleapis.com/auth/drive"],
    "youtube_token.json": ["https://www.googleapis.com/auth/youtube.upload"],
}

for out, scopes in JOBS.items():
    print(f"\n--- Sign in for {out} ---")
    flow = InstalledAppFlow.from_client_secrets_file("client_secret.json", scopes)
    creds = flow.run_local_server(port=0, prompt="consent", access_type="offline")
    with open(out, "w", encoding="utf-8") as f:
        f.write(creds.to_json())
    print("saved", out)
