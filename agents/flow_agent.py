"""Flow एजेंट: Playwright से Google Flow चलाकर हर सीन का क्लिप बनवाता है।
लॉगिन: Kaggle डेटासेट `flow-session` में कुकी फ़ाइल रखिए, नाम cookies.json (ब्राउज़र एक्सटेंशन वाली
एक्सपोर्ट) या state.json (Playwright वाली)। दोनों में से जो मिले, एजेंट वही पढ़ लेता है।"""
import json
import os
import time

from playwright.sync_api import sync_playwright

from . import drive

FLOW_URL = "https://labs.google/fx/tools/flow"
SESSION_DIR = os.environ.get("FLOW_SESSION_DIR", "/kaggle/input/flow-session")

SELECTORS = {
    "new_project": "#main-content > flow-app-shell > flow-projects-page > button > span.mdc-button__label > span",
    "prompt_box": "#main-content > flow-project-shell > flow-project-page > div > flow-project-sidenav-container > mat-sidenav-container > mat-sidenav-content > div > div > flow-prompt-box > flow-prompt-box-instruction-card-wrapper > div > div > flow-base-prompt-box > div > div > div.prompt-top-row.single-row > flow-rich-text-editor > div.prosemirror-editor > div > p",
    "generate": "#main-content > flow-project-shell > flow-project-page > div > flow-project-sidenav-container > mat-sidenav-container > mat-sidenav-content > div > div > flow-prompt-box > flow-prompt-box-instruction-card-wrapper > div > div > flow-base-prompt-box > div > div > div.bottom-controls.single-row > div > flow-generate-icon-button > button > mat-icon",
    "result_video": "#main-content > flow-project-shell > flow-project-page > div > flow-project-sidenav-container > mat-sidenav-container > mat-sidenav-content > div > div > div > div > cdk-virtual-scroll-viewport > div.cdk-virtual-scroll-content-wrapper > div.virtual-scroll-container > div:nth-child(1) > flow-grid-tile-container > flow-tile-container > div > flow-video-tile > div > video",
    "download": "#main-content > flow-project-shell > flow-editor-dispatcher > flow-scene-builder > flow-editor-header > header > div.header-right-container > div > button.mdc-icon-button.mat-mdc-icon-button.mat-mdc-button-base.mat-mdc-menu-trigger.mat-mdc-tooltip-trigger.mat-unthemed.flow-icon-button-transparent.flow-button-small.flow-icon-button-no-touch-target > mat-icon",
}
SELECTOR_CHAINS = {
    "new_project": [
        SELECTORS["new_project"],
        "flow-projects-page button",
        "button:has-text('New project')",
    ],
    "prompt_box": [
        SELECTORS["prompt_box"],
        "flow-prompt-box flow-rich-text-editor [contenteditable='true']",
        "flow-rich-text-editor .ProseMirror",
        "flow-rich-text-editor [contenteditable='true']",
        "flow-prompt-box [contenteditable='true']",
        "flow-prompt-box textarea",
        "div.prosemirror-editor [contenteditable='true']",
        "[contenteditable='true'][role='textbox']",
    ],
    "generate": [
        SELECTORS["generate"],
        "flow-generate-icon-button button",
        "button[aria-label*='Generate' i]",
        "button[aria-label*='Create' i]",
    ],
    "result_video": [
        SELECTORS["result_video"],
        "flow-video-tile video",
        "cdk-virtual-scroll-viewport video",
        "video",
    ],
    "download": [
        SELECTORS["download"],
        "flow-editor-header button.mat-mdc-menu-trigger",
        "button[aria-label*='Download' i]",
    ],
}
DISMISS_SELECTORS = [
    "mat-dialog-container button:has-text('Get started')",
    "mat-dialog-container button:has-text('Continue')",
    "mat-dialog-container button:has-text('I agree')",
    "mat-dialog-container button:has-text('Accept')",
    "mat-dialog-container button:has-text('OK')",
]
GENERATE_TIMEOUT_MS = 10 * 60 * 1000

_SAMESITE = {"no_restriction": "None", "lax": "Lax", "strict": "Strict"}


def _convert_cookie(c):
    """ब्राउज़र-एक्सटेंशन की कुकी को Playwright के रूप में बदलता है।"""
    out = {
        "name": c["name"],
        "value": c["value"],
        "domain": c["domain"],
        "path": c.get("path", "/"),
        "secure": bool(c.get("secure", False)),
        "httpOnly": bool(c.get("httpOnly", False)),
        "sameSite": _SAMESITE.get(str(c.get("sameSite", "")).lower(), "Lax"),
    }
    exp = c.get("expirationDate")
    if exp and not c.get("session"):
        out["expires"] = float(exp)
    return out


def _find_session_file():
    """SESSION_DIR और पूरे /kaggle/input में state.json या cookies.json ढूँढता है।"""
    roots = [SESSION_DIR]
    if os.path.isdir("/kaggle/input") and "/kaggle/input" not in roots:
        roots.append("/kaggle/input")

    all_files = []
    for root in roots:
        if not os.path.exists(root):
            continue
        for dirpath, _dirs, files in os.walk(root):
            for fn in sorted(files):
                all_files.append(os.path.join(dirpath, fn))

    for kind, patterns in (
        ("state", ("state.json", "state")),
        ("cookies", ("cookies.json", "cookies.json.txt", "cookies", "cookie")),
    ):
        for pat in patterns:
            for path in all_files:
                if os.path.basename(path).lower() == pat:
                    return kind, path
        if kind == "cookies":
            for path in all_files:
                bn = os.path.basename(path).lower()
                if "cookie" in bn and ("." not in bn or bn.endswith((".json", ".txt"))):
                    return kind, path

    seen = ", ".join(all_files[:15]) if all_files else "कुछ नहीं मिला (/kaggle/input खाली)"
    raise RuntimeError(
        f"flow-session डेटासेट में cookies.json या state.json नहीं मिली (मिला: {seen})"
    )


def _new_context(browser):
    kind, path = _find_session_file()
    print(f"[flow] सेशन फ़ाइल मिली ({kind}): {path}")
    if kind == "state":
        return browser.new_context(storage_state=path, accept_downloads=True)

    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict):
        if "origins" in raw:
            return browser.new_context(storage_state=path, accept_downloads=True)
        raw = raw.get("cookies", [])
    cookies = [_convert_cookie(c) for c in raw if isinstance(c, dict) and "name" in c and "domain" in c]
    if not cookies:
        raise RuntimeError(f"{path} में कोई वैध कुकी नहीं मिली")
    ctx = browser.new_context(accept_downloads=True)
    ctx.add_cookies(cookies)
    return ctx


def _wait_visible(page, key, timeout_ms=30000, dismiss_dialogs=False):
    """SELECTOR_CHAINS में से जो भी सिलेक्टर दिखे उसे लौटाता है।"""
    deadline = time.time() + timeout_ms / 1000.0
    chains = SELECTOR_CHAINS[key]
    while time.time() < deadline:
        for sel in chains:
            loc = page.locator(sel).first
            try:
                if loc.count() > 0 and loc.is_visible():
                    return loc
            except Exception:
                pass
        if dismiss_dialogs:
            for dsel in DISMISS_SELECTORS:
                dloc = page.locator(dsel).first
                try:
                    if dloc.count() > 0 and dloc.is_visible():
                        dloc.click()
                        break
                except Exception:
                    pass
        time.sleep(0.5)
    raise TimeoutError(f"{key} नहीं मिला ({timeout_ms}ms)")


def _download_clip(page, out):
    btn = _wait_visible(page, "download", 30000)
    try:
        with page.expect_download(timeout=20000) as dl:
            btn.click()
        dl.value.save_as(out)
        return
    except Exception:
        menu = page.locator(".mat-mdc-menu-panel [role='menuitem'], [role='menu'] [role='menuitem']")
        for i in range(menu.count()):
            item = menu.nth(i)
            txt = (item.inner_text() or "").lower()
            if "download" in txt or "mp4" in txt or "original" in txt:
                with page.expect_download(timeout=120000) as dl:
                    item.click()
                dl.value.save_as(out)
                return
        if menu.count() > 0 and menu.first.is_visible():
            with page.expect_download(timeout=120000) as dl:
                menu.first.click()
            dl.value.save_as(out)
            return
        raise


def run(task):
    tid = task["id"]
    drive.download(f"{tid}_script.json", f"{tid}_script.json")
    scenes = json.load(open(f"{tid}_script.json", encoding="utf-8"))["scenes"]
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        ctx = _new_context(browser)
        page = ctx.new_page()
        try:
            for i, sc in enumerate(scenes):
                out = f"{tid}_scene{i:02d}.mp4"
                if os.path.exists(out) or drive.download(out, out):
                    continue  # यह क्लिप पहले बन चुका है
                page.goto(FLOW_URL)
                if "accounts.google.com" in page.url:
                    raise RuntimeError(
                        "Flow लॉगिन नहीं हुआ (accounts.google.com पर गया) — ताज़ा cookies डालिए"
                    )
                _wait_visible(page, "new_project", 30000, dismiss_dialogs=True).click()
                # प्रॉम्प्ट बॉक्स एडिटर है, इसलिए fill की जगह क्लिक करके टाइप
                _wait_visible(page, "prompt_box", 45000, dismiss_dialogs=True).click()
                page.keyboard.type(sc["visual_prompt"], delay=15)
                _wait_visible(page, "generate", 30000).click()
                _wait_visible(page, "result_video", GENERATE_TIMEOUT_MS)
                _download_clip(page, out)
                drive.upload(out)
        except Exception as err:
            try:
                dbg = f"{tid}_flow_debug.png"
                page.screenshot(path=dbg, full_page=False)
                drive.upload(dbg)
            except Exception:
                pass
            raise RuntimeError(f"url={page.url} | {err}") from err
        finally:
            browser.close()
