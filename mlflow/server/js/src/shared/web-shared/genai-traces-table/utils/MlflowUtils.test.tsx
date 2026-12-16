/**
 * NOTE: this code file was automatically migrated to TypeScript using ts-migrate and
 * may contain multiple `any` type annotations and `@ts-expect-error` directives.
 * If possible, please improve types while making changes to this file. If the type
 * annotations are already looking good, please remove this comment.
 */

import { test, expect } from '@jest/globals';

import MlflowUtils from './MlflowUtils';

test('getExperimentChatSessionPageRoute encodes session IDs', () => {
  expect(MlflowUtils.getExperimentChatSessionPageRoute('1', 'plain-id')).toEqual(
    '/experiments/1/chat-sessions/plain-id',
  );
  expect(MlflowUtils.getExperimentChatSessionPageRoute('1', 'web/3f9c2a')).toEqual(
    '/experiments/1/chat-sessions/web%2F3f9c2a',
  );
  expect(MlflowUtils.getExperimentChatSessionPageRoute('1', 'order#1001')).toEqual(
    '/experiments/1/chat-sessions/order%231001',
  );
  expect(MlflowUtils.getExperimentChatSessionPageRoute('1', 'Zm9v+YmFy/cXV4==')).toEqual(
    '/experiments/1/chat-sessions/Zm9v%2BYmFy%2FcXV4%3D%3D',
  );
});

test('baseName', () => {
  expect(MlflowUtils.baseName('foo')).toEqual('foo');
  expect(MlflowUtils.baseName('foo/bar/baz')).toEqual('baz');
  expect(MlflowUtils.baseName('/foo/bar/baz')).toEqual('baz');
  expect(MlflowUtils.baseName('file:///foo/bar/baz')).toEqual('baz');
});

test('renderNotebookSource', () => {
  const notebookId = '12345678';
  const revisionId = '987654';
  const runUuid = '1133557799';
  const sourceName = '/Users/test/iris_feature';
  const nameOverride = 'some feature';
  const queryParams = '?o=123456789';

  expect(MlflowUtils.renderNotebookSource(null, null, null, null, sourceName, null)).toEqual('iris_feature');
  expect(MlflowUtils.renderNotebookSource(null, notebookId, null, null, sourceName, null)).toMatchInlineSnapshot(`
    <a
      href="http://localhost/#notebook/12345678"
      onClick={[Function]}
      target="_top"
      title="/Users/test/iris_feature"
    >
      iris_feature
    </a>
  `);
  expect(MlflowUtils.renderNotebookSource(null, notebookId, revisionId, null, sourceName, null)).toMatchInlineSnapshot(`
    <a
      href="http://localhost/#notebook/12345678/revision/987654"
      onClick={[Function]}
      target="_top"
      title="/Users/test/iris_feature"
    >
      iris_feature
    </a>
  `);
  expect(MlflowUtils.renderNotebookSource(null, notebookId, revisionId, runUuid, null, null)).toMatchInlineSnapshot(`
    <a
      href="http://localhost/#notebook/12345678/revision/987654/mlflow/run/1133557799"
      onClick={[Function]}
      target="_top"
      title="revision 987654 of notebook 12345678"
    >
      revision 987654 of notebook 12345678
    </a>
  `);
  expect(MlflowUtils.renderNotebookSource(null, notebookId, revisionId, runUuid, sourceName, null, nameOverride))
    .toMatchInlineSnapshot(`
    <a
      href="http://localhost/#notebook/12345678/revision/987654/mlflow/run/1133557799"
      onClick={[Function]}
      target="_top"
      title="/Users/test/iris_feature"
    >
      some feature
    </a>
  `);
  expect(MlflowUtils.renderNotebookSource(queryParams, notebookId, revisionId, runUuid, sourceName, null))
    .toMatchInlineSnapshot(`
    <a
      href="http://localhost/?o=123456789#notebook/12345678/revision/987654/mlflow/run/1133557799"
      onClick={[Function]}
      target="_top"
      title="/Users/test/iris_feature"
    >
      iris_feature
    </a>
  `);
  expect(
    MlflowUtils.renderNotebookSource(
      queryParams,
      notebookId,
      revisionId,
      runUuid,
      sourceName,
      // @ts-expect-error TS(2345): Argument of type '"http://databricks"' is not assi... Remove this comment to see the full error message
      'http://databricks',
      null,
    ),
  ).toMatchInlineSnapshot(`
    <a
      href="http://databricks/?o=123456789#notebook/12345678/revision/987654/mlflow/run/1133557799"
      onClick={[Function]}
      target="_top"
      title="/Users/test/iris_feature"
    >
      iris_feature
    </a>
  `);
});

test('renderJobSource', () => {
  const jobId = '123456';
  const jobRunId = '98765';
  const jobName = 'job xxx';
  const nameOverride = 'random text';
  const queryParams = '?o=123456789';

  expect(MlflowUtils.renderJobSource(null, null, null, jobName, null)).toEqual(jobName);
  expect(MlflowUtils.renderJobSource(null, jobId, null, jobName, null)).toMatchInlineSnapshot(`
    <a
      href="http://localhost/jobs/123456"
      onClick={[Function]}
      target="_top"
      title="job xxx"
    >
      job xxx
    </a>
  `);
  expect(MlflowUtils.renderJobSource(null, jobId, null, null, null)).toMatchInlineSnapshot(`
    <a
      href="http://localhost/jobs/123456"
      onClick={[Function]}
      target="_top"
      title="job 123456"
    >
      job 123456
    </a>
  `);
  expect(MlflowUtils.renderJobSource(null, jobId, jobRunId, jobName, null)).toMatchInlineSnapshot(`
    <a
      href="http://localhost/jobs/123456/runs/98765"
      onClick={[Function]}
      target="_top"
      title="job xxx"
    >
      job xxx
    </a>
  `);
  expect(MlflowUtils.renderJobSource(null, jobId, jobRunId, null, null)).toMatchInlineSnapshot(`
    <a
      href="http://localhost/jobs/123456/runs/98765"
      onClick={[Function]}
      target="_top"
      title="run 98765 of job 123456"
    >
      run 98765 of job 123456
    </a>
  `);
  expect(MlflowUtils.renderJobSource(null, jobId, jobRunId, jobName, null, nameOverride)).toMatchInlineSnapshot(`
    <a
      href="http://localhost/jobs/123456/runs/98765"
      onClick={[Function]}
      target="_top"
      title="job xxx"
    >
      random text
    </a>
  `);
  expect(MlflowUtils.renderJobSource(queryParams, jobId, jobRunId, jobName, null)).toMatchInlineSnapshot(`
    <a
      href="http://localhost/jobs/123456/runs/98765?o=123456789"
      onClick={[Function]}
      target="_top"
      title="job xxx"
    >
      job xxx
    </a>
  `);
  expect(
    // @ts-expect-error TS(2345): Argument of type '"https://databricks"' is not ass... Remove this comment to see the full error message
    MlflowUtils.renderJobSource('?o=123456789', jobId, jobRunId, jobName, 'https://databricks', null),
  ).toMatchInlineSnapshot(`
    <a
      href="https://databricks/jobs/123456/runs/98765?o=123456789"
      onClick={[Function]}
      target="_top"
      title="job xxx"
    >
      job xxx
    </a>
  `);
});

test('formatSource & renderSource', () => {
  const source_with_name = {
    'mlflow.source.name': { value: 'source' },
    'mlflow.source.type': { value: 'PROJECT' },
    'mlflow.project.entryPoint': { value: 'entry' },
  };
  expect(MlflowUtils.formatSource(source_with_name)).toEqual('source:entry');
  // @ts-expect-error TS(2554): Expected 3 arguments, but got 1.
  expect(MlflowUtils.renderSource(source_with_name)).toEqual('source:entry');

  const source_with_main = {
    'mlflow.source.name': { value: 'source1' },
    'mlflow.source.type': { value: 'PROJECT' },
    'mlflow.project.entryPoint': { value: 'main' },
  };
  expect(MlflowUtils.formatSource(source_with_main)).toEqual('source1');
  // @ts-expect-error TS(2554): Expected 3 arguments, but got 1.
  expect(MlflowUtils.renderSource(source_with_main)).toEqual('source1');

  const source_no_name = {
    'mlflow.source.name': { value: 'source2' },
    'mlflow.source.type': { value: 'PROJECT' },
  };
  expect(MlflowUtils.formatSource(source_no_name)).toEqual('source2');
  // @ts-expect-error TS(2554): Expected 3 arguments, but got 1.
  expect(MlflowUtils.renderSource(source_no_name)).toEqual('source2');

  const non_project_source = {
    'mlflow.source.name': { value: 'source3' },
    'mlflow.source.type': { value: 'NOTEBOOK' },
    'mlflow.project.entryPoint': { value: 'entry' },
  };
  expect(MlflowUtils.formatSource(non_project_source)).toEqual('source3');
  // @ts-expect-error TS(2554): Expected 3 arguments, but got 1.
  expect(MlflowUtils.renderSource(non_project_source)).toEqual('source3');

  // formatSource should return a string, renderSource should return an HTML element.
  const github_url = {
    'mlflow.source.name': { value: 'git@github.com:mlflow/mlflow-apps.git' },
    'mlflow.source.type': { value: 'PROJECT' },
    'mlflow.project.entryPoint': { value: 'entry' },
  };
  expect(MlflowUtils.formatSource(github_url)).toEqual('mlflow-apps:entry');
  // @ts-expect-error TS(2554): Expected 3 arguments, but got 1.
  expect(MlflowUtils.renderSource(github_url)).toMatchInlineSnapshot(`
    <a
      href="https://github.com/mlflow/mlflow-apps"
      onClick={[Function]}
      target="_top"
    >
      mlflow-apps:entry
    </a>
  `);

  const gitlab_url = {
    'mlflow.source.name': { value: 'git@gitlab.com:mlflow/mlflow-apps.git' },
    'mlflow.source.type': { value: 'PROJECT' },
    'mlflow.project.entryPoint': { value: 'entry' },
  };
  expect(MlflowUtils.formatSource(gitlab_url)).toEqual('mlflow-apps:entry');
  // @ts-expect-error TS(2554): Expected 3 arguments, but got 1.
  expect(MlflowUtils.renderSource(gitlab_url)).toMatchInlineSnapshot(`
    <a
      href="https://gitlab.com/mlflow/mlflow-apps"
      onClick={[Function]}
      target="_top"
    >
      mlflow-apps:entry
    </a>
  `);

  const gitlab_long_url = {
    'mlflow.source.name': { value: 'git@gitlab.com:mlflow/mlflow-apps.git#tmp' },
    'mlflow.source.type': { value: 'PROJECT' },
    'mlflow.project.entryPoint': { value: 'entry' },
  };
  expect(MlflowUtils.formatSource(gitlab_long_url)).toEqual('mlflow-apps:entry');
  // @ts-expect-error TS(2554): Expected 3 arguments, but got 1.
  expect(MlflowUtils.renderSource(gitlab_long_url)).toMatchInlineSnapshot(`
    <a
      href="https://gitlab.com/mlflow/mlflow-apps/-/tree/master/tmp"
      onClick={[Function]}
      target="_top"
    >
      mlflow-apps:entry
    </a>
  `);

  const bitbucket_url = {
    'mlflow.source.name': { value: 'git@bitbucket.org:mlflow/mlflow-apps.git' },
    'mlflow.source.type': { value: 'PROJECT' },
    'mlflow.project.entryPoint': { value: 'entry' },
  };
  expect(MlflowUtils.formatSource(bitbucket_url)).toEqual('mlflow-apps:entry');
  // @ts-expect-error TS(2554): Expected 3 arguments, but got 1.
  expect(MlflowUtils.renderSource(bitbucket_url)).toMatchInlineSnapshot(`
    <a
      href="https://bitbucket.org/mlflow/mlflow-apps"
      onClick={[Function]}
      target="_top"
    >
      mlflow-apps:entry
    </a>
  `);
});

test('getGitRepoUrl rejects non-http(s) URLs', () => {
  expect(MlflowUtils.getGitRepoUrl('https://git.custom.in/repo/dir#file/dir')).toEqual(
    'https://git.custom.in/repo/dir/tree/master/file/dir',
  );

  /* eslint-disable no-script-url */
  expect(MlflowUtils.getGitRepoUrl('javascript:alert(1)//git/a')).toBeNull();
  expect(MlflowUtils.getGitRepoUrl('JavaScript:alert(1)//git/a')).toBeNull();
  /* eslint-enable no-script-url */
});

test('setQueryParams', () => {
  expect(MlflowUtils.setQueryParams('http://localhost/foo', '?o=123')).toEqual('http://localhost/foo?o=123');
  expect(MlflowUtils.setQueryParams('http://localhost/foo?param=val', '?o=123')).toEqual('http://localhost/foo?o=123');
  expect(MlflowUtils.setQueryParams('http://localhost/foo?param=val', '?param=newval')).toEqual(
    'http://localhost/foo?param=newval',
  );
  expect(MlflowUtils.setQueryParams('https://localhost/foo?param=val', '?param=newval')).toEqual(
    'https://localhost/foo?param=newval',
  );
  expect(MlflowUtils.setQueryParams('localhost/foo?param=val', '?param=newval')).toEqual(
    'https://localhost/foo?param=newval',
  );
});

test('ensureUrlScheme', () => {
  expect(MlflowUtils.ensureUrlScheme('http://localhost/xyz/abc?o=123')).toEqual('http://localhost/xyz/abc?o=123');
  expect(MlflowUtils.ensureUrlScheme('https://localhost/xyz/abc?o=123')).toEqual('https://localhost/xyz/abc?o=123');
  expect(MlflowUtils.ensureUrlScheme('HTTPS://localhost/xyz/abc?o=123')).toEqual('HTTPS://localhost/xyz/abc?o=123');
  expect(MlflowUtils.ensureUrlScheme('localhost/xyz/abc?o=123')).toEqual('https://localhost/xyz/abc?o=123');
  expect(MlflowUtils.ensureUrlScheme('localhost/xyz/abc?o=123', 'http')).toEqual('http://localhost/xyz/abc?o=123');
  expect(MlflowUtils.ensureUrlScheme('user:pass@localhost/xyz/abc?o=123')).toEqual(
    'https://user:pass@localhost/xyz/abc?o=123',
  );
  expect(MlflowUtils.ensureUrlScheme('https://user:pass@localhost/xyz/abc?o=123')).toEqual(
    'https://user:pass@localhost/xyz/abc?o=123',
  );
  expect(MlflowUtils.ensureUrlScheme('https://localhost/xyz/abc?o=123', 'http')).toEqual(
    'https://localhost/xyz/abc?o=123',
  );
  expect(MlflowUtils.ensureUrlScheme('://localhost/xyz/abc?o=123', 'https')).toEqual('https://localhost/xyz/abc?o=123');
  expect(MlflowUtils.ensureUrlScheme('://localhost/xyz/abc?o=123', 'ws')).toEqual('ws://localhost/xyz/abc?o=123');
  expect(MlflowUtils.ensureUrlScheme('wss://localhost/xyz/abc?o=123')).toEqual('wss://localhost/xyz/abc?o=123');
  expect(MlflowUtils.ensureUrlScheme('scheme-with+symbols.123x://localhost/xyz/abc?o=123')).toEqual(
    'scheme-with+symbols.123x://localhost/xyz/abc?o=123',
  );
  expect(MlflowUtils.ensureUrlScheme('legal-schema://abc')).toEqual('legal-schema://abc');
  expect(MlflowUtils.ensureUrlScheme('illegal_schema://abc')).toEqual('https://illegal_schema://abc');
  expect(MlflowUtils.ensureUrlScheme(undefined)).toEqual(undefined);
});

test('addQueryParams', () => {
  expect(MlflowUtils.addQueryParams('', { o: null })).toEqual('');
  expect(MlflowUtils.addQueryParams('?param=val', { o: null })).toEqual('?param=val');
  expect(MlflowUtils.addQueryParams('', { o: 123 })).toEqual('?o=123');
  expect(MlflowUtils.addQueryParams('', { o: 123, param: 'val' })).toEqual('?o=123&param=val');
  expect(MlflowUtils.addQueryParams('?param=val', { o: 123 })).toEqual('?param=val&o=123');
  expect(MlflowUtils.addQueryParams('?o=456', { o: 123 })).toEqual('?o=123');
});

test('getDefaultJobRunName', () => {
  expect(MlflowUtils.getDefaultJobRunName(null, null)).toEqual('-');
  expect(MlflowUtils.getDefaultJobRunName(123, null)).toEqual('job 123');
  expect(MlflowUtils.getDefaultJobRunName(123, 456)).toEqual('run 456 of job 123');
  // @ts-expect-error TS(2345): Argument of type '7890' is not assignable to param... Remove this comment to see the full error message
  expect(MlflowUtils.getDefaultJobRunName(123, 456, 7890)).toEqual('workspace 7890: run 456 of job 123');
});

test('getDefaultNotebookRevisionName', () => {
  expect(MlflowUtils.getDefaultNotebookRevisionName(null, null)).toEqual('-');
  expect(MlflowUtils.getDefaultNotebookRevisionName(123, null)).toEqual('notebook 123');
  expect(MlflowUtils.getDefaultNotebookRevisionName(123, 456)).toEqual('revision 456 of notebook 123');
  // @ts-expect-error TS(2345): Argument of type '7890' is not assignable to param... Remove this comment to see the full error message
  expect(MlflowUtils.getDefaultNotebookRevisionName(123, 456, 7890)).toEqual(
    'workspace 7890: revision 456 of notebook 123',
  );
});

test('dropExtension', () => {
  expect(MlflowUtils.dropExtension('foo')).toEqual('foo');
  expect(MlflowUtils.dropExtension('foo.xyz')).toEqual('foo');
  expect(MlflowUtils.dropExtension('foo.xyz.zyx')).toEqual('foo.xyz');
  expect(MlflowUtils.dropExtension('foo/bar/baz.xyz')).toEqual('foo/bar/baz');
  expect(MlflowUtils.dropExtension('.foo/.bar/baz.xyz')).toEqual('.foo/.bar/baz');
  expect(MlflowUtils.dropExtension('.foo')).toEqual('.foo');
  expect(MlflowUtils.dropExtension('.foo.bar')).toEqual('.foo');
  expect(MlflowUtils.dropExtension('/.foo')).toEqual('/.foo');
  expect(MlflowUtils.dropExtension('.foo/.bar/.xyz')).toEqual('.foo/.bar/.xyz');
});

test('getGitHubRegex', () => {
  const gitHubRegex = MlflowUtils.getGitHubRegex();
  const urlAndExpected = [
    ['http://github.com/mlflow/mlflow-apps', ['/github.com/mlflow/mlflow-apps', 'mlflow', 'mlflow-apps', '']],
    ['https://github.com/mlflow/mlflow-apps', ['/github.com/mlflow/mlflow-apps', 'mlflow', 'mlflow-apps', '']],
    ['http://github.com/mlflow/mlflow-apps.git', ['/github.com/mlflow/mlflow-apps.git', 'mlflow', 'mlflow-apps', '']],
    ['https://github.com/mlflow/mlflow-apps.git', ['/github.com/mlflow/mlflow-apps.git', 'mlflow', 'mlflow-apps', '']],
    [
      'https://github.com/mlflow/mlflow#example/tutorial',
      ['/github.com/mlflow/mlflow#example/tutorial', 'mlflow', 'mlflow', 'example/tutorial'],
    ],
    [
      'https://github.com/username/repo.name#mlproject',
      ['/github.com/username/repo.name#mlproject', 'username', 'repo.name', 'mlproject'],
    ],
    ['git@github.com:mlflow/mlflow-apps.git', ['@github.com:mlflow/mlflow-apps.git', 'mlflow', 'mlflow-apps', '']],
    ['https://some-other-site.com?q=github.com/mlflow/mlflow-apps.git', [null]],
    ['ssh@some-server:mlflow/mlflow-apps.git', [null]],
  ];
  urlAndExpected.forEach((lst) => {
    const url = lst[0];
    const match = (url as any).match(gitHubRegex);
    if (match) {
      match[2] = match[2].replace(/.git/, '');
    }
    expect([].concat(match)).toEqual(lst[1]);
  });
});

test('getGitLabRegex', () => {
  const gitLabRegex = MlflowUtils.getGitLabRegex();
  const urlAndExpected = [
    ['http://gitlab.com/mlflow/mlflow-apps', ['/gitlab.com/mlflow/mlflow-apps', 'mlflow', 'mlflow-apps', '']],
    ['https://gitlab.com/mlflow/mlflow-apps', ['/gitlab.com/mlflow/mlflow-apps', 'mlflow', 'mlflow-apps', '']],
    ['http://gitlab.com/mlflow/mlflow-apps.git', ['/gitlab.com/mlflow/mlflow-apps.git', 'mlflow', 'mlflow-apps', '']],
    ['https://gitlab.com/mlflow/mlflow-apps.git', ['/gitlab.com/mlflow/mlflow-apps.git', 'mlflow', 'mlflow-apps', '']],
    [
      'https://gitlab.com/mlflow/mlflow#example/tutorial',
      ['/gitlab.com/mlflow/mlflow#example/tutorial', 'mlflow', 'mlflow', 'example/tutorial'],
    ],
    [
      'https://gitlab.com/username/repo.name#mlproject',
      ['/gitlab.com/username/repo.name#mlproject', 'username', 'repo.name', 'mlproject'],
    ],
    ['git@gitlab.com:mlflow/mlflow-apps.git', ['@gitlab.com:mlflow/mlflow-apps.git', 'mlflow', 'mlflow-apps', '']],
    ['https://some-other-site.com?q=gitlab.com/mlflow/mlflow-apps.git', [null]],
    ['ssh@some-server:mlflow/mlflow-apps.git', [null]],
  ];
  urlAndExpected.forEach((lst) => {
    const url = lst[0];
    const match = (url as any).match(gitLabRegex);
    if (match) {
      match[2] = match[2].replace(/.git/, '');
    }
    expect([].concat(match)).toEqual(lst[1]);
  });
});

test('getRegex', () => {
  const gitRegex = MlflowUtils.getGitRegex();
  const urlAndExpected = [
    [
      'https://custom.git.domain/repo/directory#project/directory',
      ['https://custom.git.domain', 'repo/directory', 'project/directory'],
    ],
    [
      'git@git.custom.in/repo/directory#project/directory',
      ['git@git.custom.in', 'repo/directory', 'project/directory'],
    ],
    ['https://some-other-site.com?q=github.com/mlflow/mlflow-apps.git', [undefined]],
    ['ssh@some-server:mlflow/mlflow-apps.git', [undefined]],
  ];
  urlAndExpected.forEach((lst) => {
    const url = lst[0];
    const match = (url as any).match(gitRegex);
    if (match) {
      match[2] = match[2].replace(/.git/, '');
    }
    expect([].concat(match?.slice(1))).toEqual(lst[1]);
  });
});

test('renderSourceFromMetadata', () => {
  // Test git repository with commit
  const gitSourceWithCommit: any = {
    trace_metadata: {
      'mlflow.source.name': 'runner.py',
      'mlflow.source.type': 'PROJECT',
      'mlflow.source.git.repoURL': 'git@github.com:username/repo.git',
      'mlflow.source.git.commit': 'b2fda8216f2568b62213ee99314f5bf4ce89be96',
    },
  };
  expect(MlflowUtils.renderSourceFromMetadata(gitSourceWithCommit)).toMatchInlineSnapshot(`
    <a
      href="https://github.com/username/repo/tree/b2fda8216f2568b62213ee99314f5bf4ce89be96/runner.py"
      onClick={[Function]}
      rel="noopener noreferrer"
      target="_blank"
    >
      runner.py
    </a>
  `);

  // Test git repository with branch
  const gitSourceWithBranch: any = {
    trace_metadata: {
      'mlflow.source.name': 'runner.py',
      'mlflow.source.type': 'PROJECT',
      'mlflow.source.git.repoURL': 'git@github.com:username/repo.git',
      'mlflow.source.git.branch': 'main',
    },
  };
  expect(MlflowUtils.renderSourceFromMetadata(gitSourceWithBranch)).toMatchInlineSnapshot(`
    <a
      href="https://github.com/username/repo/tree/main/runner.py"
      onClick={[Function]}
      rel="noopener noreferrer"
      target="_blank"
    >
      runner.py
    </a>
  `);

  // Test git repository with GitLab
  const gitSourceGitLab: any = {
    trace_metadata: {
      'mlflow.source.name': 'runner.py',
      'mlflow.source.type': 'PROJECT',
      'mlflow.source.git.repoURL': 'git@gitlab.com:username/repo.git',
      'mlflow.source.git.commit': 'b2fda8216f2568b62213ee99314f5bf4ce89be96',
    },
  };
  expect(MlflowUtils.renderSourceFromMetadata(gitSourceGitLab)).toMatchInlineSnapshot(`
    <a
      href="https://gitlab.com/username/repo/-/tree/b2fda8216f2568b62213ee99314f5bf4ce89be96/runner.py"
      onClick={[Function]}
      rel="noopener noreferrer"
      target="_blank"
    >
      runner.py
    </a>
  `);

  // Test notebook source
  const notebookSource: any = {
    trace_metadata: {
      'mlflow.source.name': 'notebook.py',
      'mlflow.source.type': 'NOTEBOOK',
      'mlflow.databricks.notebookID': '123456',
      'mlflow.databricks.notebookRevisionID': '987654',
      'mlflow.databricks.workspaceID': '0',
    },
  };
  expect(MlflowUtils.renderSourceFromMetadata(notebookSource)).toMatchInlineSnapshot(`
    <a
      href="http://localhost/#notebook/123456/revision/987654"
      onClick={[Function]}
      target="_top"
      title="notebook.py"
    >
      notebook.py
    </a>
  `);

  // Test job source
  const jobSource: any = {
    trace_metadata: {
      'mlflow.source.name': 'job.py',
      'mlflow.source.type': 'JOB',
      'mlflow.databricks.jobID': '123456',
      'mlflow.databricks.jobRunID': '987654',
      'mlflow.databricks.workspaceID': '0',
    },
  };
  expect(MlflowUtils.renderSourceFromMetadata(jobSource)).toMatchInlineSnapshot(`
    <a
      href="http://localhost/jobs/123456/runs/987654"
      onClick={[Function]}
      target="_top"
      title="job.py"
    >
      job.py
    </a>
  `);

  // Test source with no type
  const noTypeSource: any = {
    trace_metadata: {
      'mlflow.source.name': 'file.py',
    },
  };
  expect(MlflowUtils.renderSourceFromMetadata(noTypeSource)).toEqual('file.py');

  // Test source with no name
  const noNameSource: any = {
    trace_metadata: {
      'mlflow.source.type': 'PROJECT',
    },
  };
  expect(MlflowUtils.renderSourceFromMetadata(noNameSource)).toEqual('');
});
