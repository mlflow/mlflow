# Visual aids in comments

1. **Takeaway:** Choose one point the reader should understand. State it in a short,
   plain-language headline that makes sense without reading the issue.
2. **Mechanism:** Use position, order, connections, or scale to show how events, values,
   or resources relate. Use verified names and values. Mark illustrative steps clearly.
3. **Changes:** When proposing a PR, show the current and updated behavior side by side
   with the same inputs. Mark where the change takes effect and show the verified result
   in the diagram.
4. **Size:** Design the figure 800px wide, the width GitHub shows it at, and keep every label
   at least 14px. Never break an identifier, path, or ID mid-token.
5. **Theme:** Always use a dark theme. Keep secondary text at least as light as `#9da7b3` so
   it stays readable on the dark background.

Create a self-contained HTML file with CSS and inline SVG under `$out_dir/work`. Include
`<meta charset="utf-8">`, set text colors explicitly (including `fill` for SVG text) so labels
contrast with their background, escape any text copied from the issue, and load or send
nothing. Open it with `file://` in its own `agent-browser` session (`--session viz`), set the
viewport to 800px wide at device scale factor 2, and screenshot just the figure element into
`$out_dir/media`. Check the screenshot for clipped or overlapping text and close the session.

When including a diagram in an issue comment, place it right after the verdict line in
the initial Summary or at the end of a follow-up reply. The image Markdown counts toward
the comment length limit. If the same run includes a diagram in both the comment and
`pull_request.body`, reuse the same screenshot.
