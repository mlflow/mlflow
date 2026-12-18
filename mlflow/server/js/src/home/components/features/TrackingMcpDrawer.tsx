import {
  CopyIcon,
  Drawer,
  FileCodeIcon,
  NewWindowIcon,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { CodeSnippet } from '@databricks/web-shared/snippet';
import { useState } from 'react';
import { FormattedMessage, useIntl } from 'react-intl';
import { useIsBasicAuth } from '../../../account/hooks';
import AnthropicLogo from '../../../common/static/logos/anthropic.svg';
import AnthropicLogoDark from '../../../common/static/logos/anthropic-dark.png';
import OpenAiLogo from '../../../common/static/logos/openai.svg';
import OpenAiLogoDark from '../../../common/static/logos/openai-dark.svg';
import { getTrackingServerUri } from '../../../common/utils/trackingSnippetConnection';
import { shellQuote } from '../../../mcp-registry/installInstructions';
import { CopyButton } from '../../../shared/building_blocks/CopyButton';
import { useActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import { SetupOptionButton } from '../SetupOptionButton';

type Client = 'claude' | 'codex' | 'json';

type Snippet = { language: 'bash' | 'json' | 'toml'; text: string };

const authEnv = 'MLFLOW_MCP_AUTHORIZATION';
const basicPlaceholder = 'Basic <base64(username:password)>';

function getSetupSnippet(client: Client, url: string, workspace: string | null, basicAuth: boolean): Snippet {
  switch (client) {
    case 'claude': {
      const headers = [
        ...(basicAuth ? [`Authorization: \${${authEnv}}`] : []),
        ...(workspace ? [`X-MLFLOW-WORKSPACE: ${workspace}`] : []),
      ];
      return {
        language: 'bash',
        text: [
          `claude mcp add --transport http mlflow ${shellQuote(url)}`,
          ...headers.map((h) => `--header ${shellQuote(h)}`),
        ].join(' '),
      };
    }
    case 'codex':
      return workspace || basicAuth
        ? {
            language: 'toml',
            text: [
              '[mcp_servers.mlflow]',
              `url = ${JSON.stringify(url)}`,
              ...(basicAuth ? [`env_http_headers = { Authorization = "${authEnv}" }`] : []),
              ...(workspace ? [`http_headers = { "X-MLFLOW-WORKSPACE" = ${JSON.stringify(workspace)} }`] : []),
            ].join('\n'),
          }
        : { language: 'bash', text: `codex mcp add mlflow --url ${shellQuote(url)}` };
    case 'json': {
      const headers = {
        ...(basicAuth && { Authorization: basicPlaceholder }),
        ...(workspace && { 'X-MLFLOW-WORKSPACE': workspace }),
      };
      return {
        language: 'json',
        text: JSON.stringify(
          {
            mlflow: { type: 'http', url, ...((basicAuth || workspace) && { headers }) },
          },
          null,
          2,
        ),
      };
    }
  }
}

function SetupSnippet({
  client,
  url,
  workspace = null,
  basicAuth,
}: {
  client: Client;
  url: string;
  workspace?: string | null;
  basicAuth: boolean;
}) {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const { language, text } = getSetupSnippet(client, url, workspace, basicAuth);
  return (
    <section css={{ display: 'grid', gap: theme.spacing.sm, minWidth: 0 }}>
      <Typography.Title level={4} css={{ margin: 0 }}>
        {workspace && client === 'claude' ? (
          <FormattedMessage
            defaultMessage="To override the default workspace, use this command for {workspace} instead"
            description="Heading for the alternative Claude Code command with a workspace header"
            values={{ workspace: <code>{workspace}</code> }}
          />
        ) : workspace && client === 'codex' ? (
          <FormattedMessage
            defaultMessage="To override the default workspace, use this entry in {file} instead"
            description="Heading for the MCP configuration entry with a workspace header"
            values={{ file: <code>~/.codex/config.toml</code> }}
          />
        ) : workspace ? (
          <FormattedMessage
            defaultMessage="To override the default workspace, use this server entry instead"
            description="Heading for the manual JSON entry with a workspace header"
          />
        ) : client === 'codex' && basicAuth ? (
          <FormattedMessage
            defaultMessage="Connect Codex to your MCP server in {file}"
            description="Heading for Codex TOML setup with Basic authentication"
            values={{ file: <code>~/.codex/config.toml</code> }}
          />
        ) : client === 'json' ? (
          <FormattedMessage
            defaultMessage="Add this entry to your client's MCP server list"
            description="Heading for a named HTTP server entry to merge into a client's JSON configuration"
          />
        ) : (
          <FormattedMessage
            defaultMessage="Connect {client} to your MCP server"
            description="Heading for the command to connect Codex or Claude Code to MLflow"
            values={{ client: client === 'codex' ? 'Codex' : 'Claude Code' }}
          />
        )}
      </Typography.Title>
      <div css={{ position: 'relative', minWidth: 0 }}>
        <CopyButton
          copyText={text}
          componentId="mlflow.home.tracking_mcp.copy_snippet"
          showLabel={false}
          icon={<CopyIcon />}
          aria-label={
            language === 'bash'
              ? intl.formatMessage({ defaultMessage: 'Copy command', description: 'Copy the MCP client setup command' })
              : intl.formatMessage({
                  defaultMessage: 'Copy configuration',
                  description: 'Copy the tracking MCP client configuration',
                })
          }
          css={{ position: 'absolute', top: theme.spacing.xs, right: theme.spacing.xs, zIndex: 1 }}
        />
        <CodeSnippet
          language={language}
          theme={theme.isDarkMode ? 'duotoneDark' : 'light'}
          style={{ paddingRight: theme.spacing.xl + theme.spacing.md }}
          wrapLongLines
        >
          {text}
        </CodeSnippet>
      </div>
    </section>
  );
}

export const TrackingMcpDrawer = ({ onOpenChange }: { onOpenChange: (open: boolean) => void }) => {
  const { theme } = useDesignSystemTheme();
  const activeWorkspace = useActiveWorkspace();
  const basicAuth = useIsBasicAuth();
  const [client, setClient] = useState<Client>('codex');
  const url = `${getTrackingServerUri()}/mcp`;
  return (
    <Drawer.Root modal open onOpenChange={onOpenChange}>
      <Drawer.Content
        componentId="mlflow.home.tracking_mcp.drawer"
        width="min(900px, 96vw)"
        title={
          <FormattedMessage
            defaultMessage="Connect via MCP"
            description="Title of the tracking server MCP connection drawer"
          />
        }
      >
        <div css={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-start', gap: theme.spacing.md }}>
          <Typography.Text color="secondary">
            <FormattedMessage
              defaultMessage="Connect your AI assistant to this MLflow server to explore experiments, compare runs, and review traces."
              description="Subtitle explaining what the tracking server MCP connection enables"
            />
          </Typography.Text>
          <div css={{ display: 'flex', flexWrap: 'wrap', gap: theme.spacing.lg, width: '100%' }}>
            <aside css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm, flex: '0 1 190px' }}>
              <SetupOptionButton
                selected={client === 'codex'}
                onSelect={() => setClient('codex')}
                componentId="mlflow.home.tracking_mcp.codex"
                logo={OpenAiLogo}
                selectedLogo={OpenAiLogoDark}
              >
                Codex
              </SetupOptionButton>
              <SetupOptionButton
                selected={client === 'claude'}
                onSelect={() => setClient('claude')}
                componentId="mlflow.home.tracking_mcp.claude"
                logo={AnthropicLogo}
                selectedLogo={AnthropicLogoDark}
              >
                Claude Code
              </SetupOptionButton>
              <SetupOptionButton
                selected={client === 'json'}
                onSelect={() => setClient('json')}
                componentId="mlflow.home.tracking_mcp.json"
              >
                <FileCodeIcon aria-hidden css={{ fontSize: 28, width: 28, height: 28, flexShrink: 0 }} />
                <FormattedMessage
                  defaultMessage="MCP JSON"
                  description="Choose manual JSON setup for the MLflow MCP client"
                />
              </SetupOptionButton>
            </aside>
            <section
              css={{
                flex: '1 1 320px',
                minWidth: 0,
                display: 'grid',
                alignContent: 'start',
                gap: theme.spacing.md,
                border: `1px solid ${theme.colors.border}`,
                borderRadius: theme.borders.borderRadiusLg,
                padding: theme.spacing.lg,
              }}
            >
              {basicAuth && (
                <Typography.Text color="secondary">
                  {client === 'json' ? (
                    <FormattedMessage
                      defaultMessage="Set the Authorization header through your client's secret settings. Use {format} over HTTPS."
                      description="How to supply the Basic authorization header in generic MCP configuration"
                      values={{ format: <code>{basicPlaceholder}</code> }}
                    />
                  ) : (
                    <FormattedMessage
                      defaultMessage="Set {variable} in your client's environment to {format}. Use HTTPS for remote connections."
                      description="How to supply Basic credentials to the MCP client without storing them in configuration"
                      values={{ variable: <code>{authEnv}</code>, format: <code>{basicPlaceholder}</code> }}
                    />
                  )}
                </Typography.Text>
              )}
              <SetupSnippet client={client} url={url} basicAuth={basicAuth} />
              {activeWorkspace && (
                <SetupSnippet client={client} url={url} workspace={activeWorkspace} basicAuth={basicAuth} />
              )}
              <Typography.Text color="secondary">
                <FormattedMessage
                  defaultMessage="Learn more about MCP in the {docs}."
                  description="Footer linking to the MLflow documentation from MCP setup"
                  values={{
                    docs: (
                      <a
                        href="https://mlflow.org/docs/latest/genai/mcp/#connect-to-a-tracking-server-over-http"
                        target="_blank"
                        rel="noopener noreferrer"
                        css={{ display: 'inline-flex', gap: theme.spacing.xs, alignItems: 'center' }}
                      >
                        <FormattedMessage
                          defaultMessage="MLflow documentation"
                          description="Link to MCP documentation"
                        />
                        <NewWindowIcon css={{ fontSize: 14 }} />
                      </a>
                    ),
                  }}
                />
              </Typography.Text>
            </section>
          </div>
        </div>
      </Drawer.Content>
    </Drawer.Root>
  );
};
