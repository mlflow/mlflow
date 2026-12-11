async function isDatabricksAuthor({ github, context }) {
  const prAuthor = context.payload.pull_request.user.login;
  const { owner, repo } = context.repo;
  const prNumber = context.payload.pull_request.number;

  // Check user profile for Databricks affiliation
  const { data: user } = await github.rest.users.getByUsername({ username: prAuthor });
  if ([user.company, user.email].some((v) => /databricks/i.test(v || ""))) return true;

  // Check commit author emails for @databricks.com
  const commits = await github.paginate(github.rest.pulls.listCommits, {
    owner,
    repo,
    pull_number: prNumber,
    per_page: 100,
  });
  return commits.some((c) => /@databricks\.com$/i.test(c.commit.author.email || ""));
}

function mentionsAssignedIssue(pr, issues) {
  const issueUrls = new Set(issues.map((issue) => issue.html_url.toLowerCase()));
  // GitHub renders shorthand references and Markdown links as anchors, and omits HTML comments.
  const links = (pr.body_html ?? "").matchAll(/<a\b[^>]*?\shref="([^"]+)"/g);
  for (const [, href] of links) {
    const url = URL.parse(href, pr.html_url);
    if (url && issueUrls.has(`${url.origin}${url.pathname}`.replace(/\/$/, "").toLowerCase())) {
      return true;
    }
  }
  return false;
}

async function getCloseReason({ github, context }) {
  const association = context.payload.pull_request.author_association;
  if (["OWNER", "MEMBER", "COLLABORATOR"].includes(association)) return undefined;
  if (context.payload.pull_request.user.type === "Bot") return undefined;

  if (await isDatabricksAuthor({ github, context })) {
    const prAuthor = context.payload.pull_request.user.login;
    console.log(`PR author @${prAuthor} has Databricks affiliation. Skipping.`);
    return undefined;
  }

  const { owner, repo } = context.repo;
  const { number, user } = context.payload.pull_request;
  const results = await github.paginate(github.rest.issues.listForRepo, {
    owner,
    repo,
    assignee: user.login,
    labels: "ready,enhancement",
    state: "open",
    per_page: 100,
  });
  // The repository issues endpoint also returns pull requests.
  const assignedIssues = results.filter((item) => !item.pull_request);
  if (assignedIssues.length === 0) {
    return [
      "This PR was automatically closed because none of your assigned open issues in this repository have both the `ready` and `enhancement` labels.",
      "Once a qualifying issue is assigned to you, mention it in the PR description and ask a maintainer to reopen this PR.",
    ].join(" ");
  }

  const { data: pr } = await github.rest.pulls.get({
    owner,
    repo,
    pull_number: number,
    mediaType: { format: "html" },
  });
  if (mentionsAssignedIssue(pr, assignedIssues)) return undefined;

  return [
    "This PR was automatically closed because its description does not mention an open issue assigned to you with both the `ready` and `enhancement` labels.",
    `Mention the issue this PR addresses in the description (for example, \`Relates to #${assignedIssues[0].number}\`), then ask a maintainer to reopen this PR.`,
  ].join(" ");
}

async function main({ context, github }) {
  const commentBody = await getCloseReason({ github, context });
  if (commentBody !== undefined) {
    const prNumber = context.payload.pull_request.number;
    const { owner, repo } = context.repo;
    await github.rest.issues.createComment({
      owner,
      repo,
      issue_number: prNumber,
      body: commentBody,
    });

    await github.rest.pulls.update({
      owner,
      repo,
      pull_number: prNumber,
      state: "closed",
    });

    console.log(`PR #${prNumber} closed.`);
  }
}

module.exports = { main, getCloseReason, isDatabricksAuthor };
