// Run with: node --test .github/workflows/release-utm.test.js
const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("fs");
const { join } = require("path");
const { addUtmToMlflowLinks, releaseVersion } = require("./release-utm.js");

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

test("v3.19.0 release body: tags every mlflow.org link and nothing else", () => {
  const body = readFileSync(join(__dirname, "testdata", "release-v3.19.0.txt"), "utf8");
  const urls = [...body.matchAll(/\]\((https:\/\/mlflow\.org[^)\s]*)\)/g)].map((m) => m[1]);
  assert.equal(urls.length, 4);
  let expected = body;
  for (const url of urls) {
    expected = expected.replace(`](${url})`, `](${url}?${UTM})`);
  }
  const actual = tag(body);
  assert.equal(actual, expected);
  assert.equal(tag(actual), actual);
});
