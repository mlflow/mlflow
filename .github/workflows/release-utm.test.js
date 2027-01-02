// Run with: node --test .github/workflows/release-utm.test.js
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("fs");
const { join } = require("path");
const { addUtmToMlflowLinks, releaseVersion, tagReleaseNotes } = require("./release-utm.js");

const UTM = "utm_source=github&utm_medium=release_notes_3.19.0";
const tag = (md) => addUtmToMlflowLinks(md, UTM);

test("appends to plain, query and fragment URLs", () => {
  assert.equal(tag("[a](https://mlflow.org)"), `[a](https://mlflow.org?${UTM})`);
  assert.equal(
    tag("[a](https://mlflow.org/docs/?x=1#sec)"),
    `[a](https://mlflow.org/docs/?x=1&${UTM}#sec)`
  );
  assert.equal(
    tag('<a href="https://www.mlflow.org/blog#top">b</a>'),
    `<a href="https://www.mlflow.org/blog?${UTM}#top">b</a>`
  );
  assert.equal(tag('[a](https://mlflow.org/x "t")'), `[a](https://mlflow.org/x?${UTM} "t")`);
});

test("leaves existing utm_ alone and is idempotent", () => {
  const md = "[a](https://mlflow.org/?utm_source=x)";
  assert.equal(tag(md), md);
  for (const amp of ["&amp;", "&#38;", "&#x26;"]) {
    const href = `<a href="https://mlflow.org/docs/?x=1${amp}utm_source=newsletter">a</a>`;
    assert.equal(tag(href), href);
  }
  const once = tag("[a](https://mlflow.org/docs/) [b](https://mlflow.org/#f)");
  assert.equal(tag(once), once);
});

test("skips fenced and inline code", () => {
  const md = [
    "```bash",
    "curl -LsSf https://mlflow.org/wizard/setup.sh | sh",
    "[a](https://mlflow.org/in-fence)",
    "```",
    "> ```",
    '> <a href="https://mlflow.org/quoted-fence">x</a>',
    "> ```",
    "`[a](https://mlflow.org/inline)` and ``[b](https://mlflow.org/double)``",
    "",
  ].join("\n");
  assert.equal(tag(md), md);
  assert.equal(
    tag("```\ncode\n```\n[a](https://mlflow.org/after)"),
    `\`\`\`\ncode\n\`\`\`\n[a](https://mlflow.org/after?${UTM})`
  );
});

test("skips other hosts, subdomains, lookalikes and images", () => {
  const md = [
    "[a](https://demo.mlflow.org/)",
    "[b](https://pypi.org/project/mlflow/)",
    "[c](https://mlflow.org.evil.com/)",
    "![img](https://mlflow.org/img/logo.svg)",
    '<img src="https://mlflow.org/img/logo.svg">',
    "https://mlflow.org/bare",
  ].join("\n");
  assert.equal(tag(md), md);
  assert.equal(
    tag("[![badge](https://mlflow.org/b.svg)](https://mlflow.org/docs)"),
    `[![badge](https://mlflow.org/b.svg)](https://mlflow.org/docs?${UTM})`
  );
});

test("releaseVersion only accepts v<version> tags", () => {
  assert.equal(releaseVersion("v3.20.0"), "3.20.0");
  assert.equal(releaseVersion("v3.20.0rc0"), "3.20.0rc0");
  assert.equal(releaseVersion("nightly"), null);
  assert.equal(releaseVersion("model-catalog/latest"), null);
});

test("inline code does not span a blank line", () => {
  assert.equal(
    tag("a ` b\n\n[c](https://mlflow.org/c) ` d"),
    `a \` b\n\n[c](https://mlflow.org/c?${UTM}) \` d`
  );
  const md = "`x\n[c](https://mlflow.org/c)`";
  assert.equal(tag(md), md);
});

test("v3.19.0 release body excerpt: tags every mlflow.org link and nothing else", () => {
  const body = readFileSync(join(__dirname, "testdata", "release-v3.19.0.txt"), "utf8");
  const urls = [
    "https://mlflow.org/docs/latest/genai/eval-monitor/ai-insights/detect-issues/",
    "https://mlflow.org/docs/latest/genai/tracing/search-traces/",
    "https://mlflow.org/docs/latest/genai/datasets/",
    "https://mlflow.org/docs/latest/self-hosting/architecture/backend-store/",
  ];
  let expected = body;
  for (const url of urls) {
    assert.ok(expected.includes(`](${url})`));
    expected = expected.replace(`](${url})`, `](${url}?${UTM})`);
  }
  const actual = tag(body);
  assert.equal(actual, expected);
  assert.ok(actual.includes("[tracing](https://mlflow.org/docs/latest/genai/tracing/)"));
  assert.equal(tag(actual), actual);
});

function mockGithub({ body, latestId, latestError }) {
  const updates = [];
  const github = {
    rest: {
      repos: {
        getRelease: async () => ({ data: { id: 1, body } }),
        getLatestRelease: async () => {
          if (latestError) throw latestError;
          return { data: { id: latestId } };
        },
        updateRelease: async (params) => updates.push(params),
      },
    },
  };
  return { github, updates };
}

function releaseContext(tagName) {
  return { payload: { release: { id: 1, tag_name: tagName } }, repo: { owner: "o", repo: "r" } };
}

const core = { info: () => {} };
const LINK = "[a](https://mlflow.org/docs/)";

test("tagReleaseNotes keeps Latest on the latest release", async () => {
  const { github, updates } = mockGithub({ body: LINK, latestId: 1 });
  await tagReleaseNotes({ context: releaseContext("v3.20.0"), github, core });
  assert.deepEqual(updates, [
    {
      owner: "o",
      repo: "r",
      release_id: 1,
      body: "[a](https://mlflow.org/docs/?utm_source=github&utm_medium=release_notes_3.20.0)",
      make_latest: "true",
    },
  ]);
});

test("tagReleaseNotes does not move Latest onto an old-line patch", async () => {
  const { github, updates } = mockGithub({ body: LINK, latestId: 2 });
  await tagReleaseNotes({ context: releaseContext("v3.8.3"), github, core });
  assert.equal(updates.length, 1);
  assert.equal(updates[0].make_latest, "false");
});

test("tagReleaseNotes omits make_latest when there is no latest release", async () => {
  const { github, updates } = mockGithub({ body: LINK, latestError: { status: 404 } });
  await tagReleaseNotes({ context: releaseContext("v3.20.0"), github, core });
  assert.equal(updates.length, 1);
  assert.ok(!("make_latest" in updates[0]));
});

test("tagReleaseNotes rethrows non-404 errors from getLatestRelease", async () => {
  const { github, updates } = mockGithub({ body: LINK, latestError: { status: 500 } });
  await assert.rejects(tagReleaseNotes({ context: releaseContext("v3.20.0"), github, core }));
  assert.equal(updates.length, 0);
});

test("tagReleaseNotes skips non-version tags and unchanged bodies", async () => {
  for (const [tagName, body] of [
    ["nightly", LINK],
    ["model-catalog/latest", LINK],
    ["v3.20.0", "no links"],
  ]) {
    const { github, updates } = mockGithub({ body, latestId: 1 });
    await tagReleaseNotes({ context: releaseContext(tagName), github, core });
    assert.equal(updates.length, 0);
  }
});
