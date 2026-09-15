# VS Code / Codex "Error loading webview … Could not register service worker: InvalidStateError" — diagnosed, fix handed back (NOT run)

**2026-09-14 16:05. Not a project task: the operator's VS Code (snap rev 263 = 1.137.0, refreshed 2026-09-13 11:39 from rev 261 = 1.136.1)
cannot boot ANY webview — the Codex extension is only where it was noticed. No file in any repo was touched; `mcp__ide__getDiagnostics` is
empty (the repo has no VS Code diagnostics). The fix below was NOT executed because this Claude session runs INSIDE the VS Code integrated
terminal (`claude` 29440 → bash 29279 → pty host 23077 → main 21587) and step 1 kills it.**

## 1. Evidence chain (all from `~/.config/Code/`, no guessing)

| where | what |
|---|---|
| `logs/20260914T155234/window1/exthost/openai.chatgpt/Codex.log` | extension healthy (`Spawning codex app-server`, `Initialize received id=1`) then `[CodexWebviewProvider] Webview renderer did not become ready … reason=renderer_ready_timeout receivedWebviewMessage=false` ×4 (sidebar + panel, before AND after the 15:55:30 extension-host restart) |
| the error string itself | is VS Code's webview bootstrap (`out/vs/workbench/contrib/webview/browser/pre/index.html`), raised before any extension code loads → every webview is affected (markdown preview, release notes, Codex, …) |
| `Service Worker/ScriptCache/` | one SW script per VS Code version ever run; newest = **2026-09-10 00:48** (on 1.136.1). Nothing written by the 15:22 / 15:52 sessions on 1.137.0 → the new build's webview SW has never registered |
| `Service Worker/Database/000003.log` (leveldb WAL, mtime 09-10) | origins stuck at old SW versions (`0hijepq4…` v=4, `1fp85i0…` v=5) beside others on v=6; both Codex origins (`1j2g6j7…` sidebar, `1e3c9da8…` panel, derived from the salts in `memento/webviewViews.origins` / `memento/mainThreadWebviewPanel.origins` via `BigInt(sha256(JSON{parentOrigin:"vscode-file://vscode-app",salt})).toString(32)`) are on v=6 — they worked before the refresh; `register()` now fails BEFORE touching the DB |
| shipped `service-worker.js` | `VERSION = 6` on both rev 261 and 263 — so this is not a version bump; it is the Chromium storage state for those origins being wedged |
| processes | one live VS Code (21587); 3 orphaned python LSP servers (8433–8435, ms-python black/pylint/isort, 40 min old, reparented to `systemd --user`) from an earlier extension host — harmless for the SW but the upstream thread says kill everything |
| unrelated but seen | `bwrap` `userns_create` AppArmor "ALLOWED" events at 15:22:23 / 15:52:38 / 15:55:41 = Codex app-server sandbox, complain mode, coincides with "Spawning codex app-server"; disk 4.5 GB free (96 %) — not the cause (SW store is 244 KB) |

## 2. Root cause

Upstream Chromium bug in VS Code's webview service worker, open since 2021: microsoft/vscode#125993 (`upstream`, `chromium`, `webview`);
#247035 (2025) closed as its duplicate. The thread's pattern is exactly this machine's: appears after a VS Code update (snap auto-refresh
here), survives window reload / extension-host restart, is **per webview origin** (2026-08-30 comment), and the only recovery with a
controlled before/after is quitting ALL VS Code processes and resetting `~/.config/Code/Service Worker` (2026-07-10 comment, same
`openai.chatgpt` webview provider). No VS Code build fixes it; a `Developer: Reset Webview Service Worker` command was requested, not shipped.

## 3. The fix — run from a STANDALONE terminal (Ctrl+Alt+T), not the VS Code terminal

```bash
# 1. quit VS Code (File > Exit), then make sure nothing survived
killall code; sleep 2
pkill -f 'bundled/tool/lsp_server.py'          # the 3 orphaned ms-python servers
pgrep -af 'snap/code|vscode/extensions' && echo "STILL RUNNING — kill those PIDs" || echo "clean"
# 2. move the wedged store aside (keep it — it is the diff for the upstream issue if wanted)
mv ~/.config/Code/"Service Worker" ~/.config/Code/"Service Worker.wedged-2026-09-14"
# 3. relaunch
code /mnt/data/oscbf-piper-fork
```

Verify: `ls -la ~/.config/Code/"Service Worker"/ScriptCache/` shows a file dated today, and the newest
`~/.config/Code/logs/*/window1/exthost/openai.chatgpt/Codex.log` shows `React root render requested` with no `renderer_ready_timeout`.
If still broken with a fresh store, the next split is `code --disable-extensions` + open a markdown preview (isolates VS Code-level vs
extension), then `sudo snap revert code` (back to rev 261 / 1.136.1, still on disk).

**Update 16:20 — the fix is now a reusable detached script, `~/.config/Code/swfix/fix_webview_sw.sh`** (grace period → graceful SIGTERM of the
main → SIGTERM/SIGKILL every `/snap/code/` and `.vscode/extensions/` survivor → `mv` the store aside → relaunch the 4-folder workspace in its own
`systemd-run --user` unit → 150 s verification → appends a §6 verdict here; log in `~/.config/Code/swfix/fix_<stamp>.log`). Its process
detection was dry-run against the live tree (main = 21587 only; the claude process is not matched). Launching it from the Claude session was
DENIED by the harness auto-mode classifier ("Interfere With Workloads") — correct call, it closes the editor — so the operator fires it:

```bash
systemd-run --user --collect --setenv=GRACE=45 --unit=vscode-swfix-$(date +%s) \
  bash ~/.config/Code/swfix/fix_webview_sw.sh ~/.config/Code/Workspaces/1782386143283/workspace.json
```

## 4. It will recur on the next snap auto-refresh (thread: "after every update from Snap")

Options, in order of least change: keep §3 as a script; `sudo snap refresh --hold code` so refreshes happen only when chosen (then run §3
right after each one); or move to Microsoft's `.deb` apt repo (removes the snap-refresh trigger, does not remove the underlying Chromium bug).

## 5. Retractions / limits

- I first read the vague "vs code bug" as an IDE-diagnostics question and pulled `getDiagnostics` (empty) before the error text arrived; nothing was concluded from that.
- The "since the refresh, register() fails before reaching the DB" claim rests on file mtimes (WAL not appended today, no new ScriptCache entry) — a Chromium trace (`code --enable-tracing=ServiceWorker`) would make it direct; not run.

## 6. Result of the detached fix run (2026-09-14_161107) — written by `~/.config/Code/swfix/fix_webview_sw.sh`

- verdict: **PASS**
- wedged store kept at: `/home/guerbej/.config/Code/Service Worker.wedged-2026-09-14_161107`
- new ScriptCache entry: `/home/guerbej/.config/Code/Service Worker/ScriptCache/index-dir/the-real-index`
- Codex.log: `/home/guerbej/.config/Code/logs/20260914T161200/window1/exthost/openai.chatgpt/Codex.log` (renderer_ready_timeout hit: 0)
- full log: `/home/guerbej/.config/Code/swfix/fix_2026-09-14_161107.log`
