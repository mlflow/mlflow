import { useState, type ComponentProps, type ReactNode } from 'react';
import { Button, ChevronDownIcon, ChevronRightIcon, Typography, useDesignSystemTheme } from '@databricks/design-system';
import ArtifactPage from './ArtifactPage';

export interface ArtifactBrowserSource {
  id: string;
  name: string;
  artifactPageProps: ComponentProps<typeof ArtifactPage>;
}

export const ArtifactBrowser = ({
  sections,
  initialSourceId,
  useAutoHeight,
}: {
  sections: { heading: ReactNode; sources: ArtifactBrowserSource[] }[];
  initialSourceId: string;
  useAutoHeight?: boolean;
}) => {
  const { theme } = useDesignSystemTheme();
  const [previewContainer, setPreviewContainer] = useState<HTMLDivElement | null>(null);
  const [activeSourceId, setActiveSourceId] = useState(initialSourceId);
  // Keep a visited source mounted so closing its tree preserves its expansion and preview.
  const [openSources, setOpenSources] = useState({ [initialSourceId]: true });

  const toggleSource = (id: string) => {
    if (!openSources[id]) setActiveSourceId(id);
    setOpenSources((current) => ({ ...current, [id]: !current[id] }));
  };

  return (
    <div
      css={{
        display: 'flex',
        flex: useAutoHeight ? 1 : undefined,
        overflow: 'auto',
        width: '100%',
      }}
    >
      <div css={{ width: 260, flexShrink: 0, overflow: 'auto', borderRight: `1px solid ${theme.colors.border}` }}>
        {sections.map(({ heading, sources }) => (
          <div key={sources[0].id} css={{ padding: theme.spacing.sm }}>
            <Typography.Text bold>{heading}</Typography.Text>
            {sources.map(({ id, name, artifactPageProps }) => (
              <div key={id}>
                <Button
                  componentId="mlflow.artifact-browser.source"
                  type="tertiary"
                  aria-expanded={Boolean(openSources[id])}
                  icon={openSources[id] ? <ChevronDownIcon /> : <ChevronRightIcon />}
                  onClick={() => toggleSource(id)}
                  css={{ maxWidth: '100%', justifyContent: 'flex-start' }}
                >
                  <Typography.Text ellipsis>{name}</Typography.Text>
                </Button>
                {id in openSources && (
                  <div hidden={!openSources[id]} css={{ paddingLeft: theme.spacing.sm }}>
                    <ArtifactPage
                      {...artifactPageProps}
                      sourceView={{
                        previewContainer: activeSourceId === id ? previewContainer : null,
                        onSelect: () => setActiveSourceId(id),
                      }}
                    />
                  </div>
                )}
              </div>
            ))}
          </div>
        ))}
      </div>
      <div
        ref={setPreviewContainer}
        css={{ flex: 1, display: 'flex', flexDirection: 'column', minWidth: 400, overflow: 'hidden' }}
      />
    </div>
  );
};
