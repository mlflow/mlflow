# Browser checks and evidence

Use `--input-mode human` on local MLflow URLs, and initialize each session on its first `open`:

```bash
agent-browser --session review --input-mode human \
  --init-script "$trusted_checkout/.claude/scripts/browser-init.js" open <url>
```

Open a page you can address simply (an experiment, run, or model), then click through to the
changed view the way a user would. Hand-built URLs with query parameters often load an empty
view without an error. Open a deep link directly only when the link itself is under review,
and then in a fresh session.

## Themes

MLflow reads the theme from local storage when the page loads. The first load of a session
stores the system preference, so the starting theme varies and `set media dark` has no effect
afterwards. Set the key and reload for each theme, `true` for dark and `false` for light:

```bash
agent-browser --session review storage local set _mlflow_dark_mode_toggle_enabled true
agent-browser --session review reload
```

Capture each theme under its own name, such as `<name>-light.png` and `<name>-dark.png`, and
pass `"dark"` as the caption theme on dark pages. A capture supports only what you did in
that theme. Show a state change with a visible state or a server readback.

## Evidence for findings

Capture every finding you reproduce in the browser and cite it in its inline comment. Before
choosing a screenshot, ask: would a reviewer who sees only this image understand why the state
is wrong? If the answer depends on something done earlier (a selection, a search, a page
change, a Back press), record a short video instead. For a regression, capture the same steps
on the base and the PR.

## Screenshots

Close panels, popups, and hints that cover or squeeze the page. Capture a screenshot when it
shows the result of a check, and look at it before citing it. Look into anything in it that
looks wrong:

```bash
agent-browser --session review screenshot "$tmp_dir/out/media/<name>.png"
```

## Recordings

1. Rehearse with stable selectors, and hide side panels, popups, and onboarding hints that cover
   the page. Refs like `@e12` do not persist across sessions, so don't use them in the steps
   you save.
2. Save the commands to `$tmp_dir/work/steps.json`, e.g. `[["click", "<selector>"], ["wait", "500"]]`.
3. Close the rehearsal session, reset data if the flow changed it, and reopen a fresh session
   with the `open` command above. A fresh session loses the theme, so set it again before
   `record start`.
4. Replay while recording:

```bash
agent-browser --session review record start "$tmp_dir/out/media/<name>.mp4" --cursor --contact-sheet
timeout 120 agent-browser --session review batch --bail < "$tmp_dir/work/steps.json"
agent-browser --session review record stop
```

Add captions and short waits around subtle actions such as Back or key presses, so a viewer can
follow them: `["eval", "caption('Click Save')"]` shows one, and `caption()` hides it.
`caption(text, theme, position)` takes an optional theme and position.

Inspect the contact sheet before citing a recording. If a replay times out, retry once in a
fresh session, then fall back to screenshots.
