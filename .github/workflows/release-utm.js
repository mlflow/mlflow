const MLFLOW_HOSTS = new Set(["mlflow.org", "www.mlflow.org"]);
const FENCE_RE = /^(?:[ \t]*>)*[ \t]{0,3}(`{3,}|~{3,})/;
// Inline code spans cannot cross a blank line (paragraph boundary).
const INLINE_CODE_RE = /(?<!`)(`+)(?!`)(?:(?!\r?\n[ \t]*\r?\n)[\s\S])*?(?<!`)\1(?!`)/g;
const MD_LINK_TARGET_RE = /\]\(\s*<?(https?:\/\/[^\s)>]+)/g;
const HREF_RE = /(\bhref\s*=\s*)(["'])(https?:\/\/[^"']+)\2/gi;

function isMlflowUrl(url) {
  try {
    return MLFLOW_HOSTS.has(new URL(url).hostname.toLowerCase());
  } catch {
    return false;
  }
}

function addUtmToUrl(url, utm) {
  const decodedUrl = url.replace(/&(?:amp|#0*38|#x0*26);/gi, "&");
  if (!isMlflowUrl(url) || /[?&]utm_/i.test(decodedUrl)) {
    return url;
  }
  const hashIndex = url.indexOf("#");
  const base = hashIndex === -1 ? url : url.slice(0, hashIndex);
  const fragment = hashIndex === -1 ? "" : url.slice(hashIndex);
  const sep = !base.includes("?") ? "?" : /[?&]$/.test(base) ? "" : "&";
  return `${base}${sep}${utm}${fragment}`;
}

// A `](` closes an image when its matching `[` is preceded by `!`.
function isImageTarget(text, closeBracketIndex) {
  let depth = 0;
  for (let i = closeBracketIndex; i >= 0; i--) {
    if (text[i] === "]") depth++;
    else if (text[i] === "[" && --depth === 0) return text[i - 1] === "!";
  }
  return false;
}

function tagProse(text, utm) {
  return text
    .replace(MD_LINK_TARGET_RE, (match, url, offset) =>
      isImageTarget(text, offset) ? match : match.replace(url, addUtmToUrl(url, utm))
    )
    .replace(HREF_RE, (_, attr, quote, url) => `${attr}${quote}${addUtmToUrl(url, utm)}${quote}`);
}

function tagOutsideInlineCode(text, utm) {
  let out = "";
  let last = 0;
  for (const m of text.matchAll(INLINE_CODE_RE)) {
    out += tagProse(text.slice(last, m.index), utm) + m[0];
    last = m.index + m[0].length;
  }
  return out + tagProse(text.slice(last), utm);
}

/**
 * Append `utm` to markdown link targets and href attributes pointing at mlflow.org,
 * leaving fenced and inline code, images, other hosts and already-tagged URLs untouched.
 */
function addUtmToMlflowLinks(markdown, utm) {
  const lines = markdown.split(/(?<=\n)/);
  let out = "";
  let prose = "";
  let fence = null;
  for (const line of lines) {
    const m = line.match(FENCE_RE);
    if (fence) {
      out += line;
      if (
        m &&
        m[1][0] === fence[0] &&
        m[1].length >= fence.length &&
        !line.slice(m[0].length).trim()
      ) {
        fence = null;
      }
    } else if (m) {
      out += tagOutsideInlineCode(prose, utm) + line;
      prose = "";
      fence = m[1];
    } else {
      prose += line;
    }
  }
  return out + tagOutsideInlineCode(prose, utm);
}

function releaseVersion(tagName) {
  const m = /^v(\d+\.\d+\.\d+\S*)$/.exec(tagName || "");
  return m ? m[1] : null;
}

async function tagReleaseNotes({ context, github, core }) {
  const { tag_name: tagName, id: releaseId } = context.payload.release;
  const version = releaseVersion(tagName);
  if (!version) {
    core.info(`Skipping non-version tag: ${tagName}`);
    return;
  }
  const { owner, repo } = context.repo;
  const { data: release } = await github.rest.repos.getRelease({
    owner,
    repo,
    release_id: releaseId,
  });
  const body = release.body || "";
  const updated = addUtmToMlflowLinks(
    body,
    `utm_source=github&utm_medium=release_notes_${version}`
  );
  if (updated === body) {
    core.info("No mlflow.org links to tag.");
    return;
  }
  // updateRelease may default make_latest to true, which would move "Latest" onto an old-line patch.
  const params = { owner, repo, release_id: releaseId, body: updated };
  try {
    const { data: latest } = await github.rest.repos.getLatestRelease({ owner, repo });
    params.make_latest = latest.id === release.id ? "true" : "false";
  } catch (error) {
    if (error.status !== 404) throw error;
  }
  await github.rest.repos.updateRelease(params);
  core.info(`Tagged mlflow.org links in release ${tagName}.`);
}

module.exports = { addUtmToMlflowLinks, releaseVersion, tagReleaseNotes };
