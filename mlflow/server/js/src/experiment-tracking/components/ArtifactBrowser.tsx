import { useState, type ComponentProps, type ReactNode } from 'react';
import { Button, ChevronDownIcon, ChevronRightIcon, Typography, useDesignSystemTheme } from '@databricks/design-system';
import ArtifactPage from './ArtifactPage';
import { useSelectedArtifactBySearchParam } from './run-page/hooks/useSelectedArtifactBySearchParam';

export interface ArtifactBrowserSource {
  id: string;
  name: string;
  artifactPageProps: ComponentProps<typeof ArtifactPage>;
}

export const SingleSourceArtifactBrowser = ({ id, ...props }: ComponentProps<typeof ArtifactPage> & { id: string }) => {
  const [linkedArtifact, setSelectedArtifact, revision] = useSelectedArtifactBySearchParam();
  const initialPath = linkedArtifact?.sourceId === id ? linkedArtifact.artifactPath : undefined;

  return (
    <ArtifactPage
      key={revision}
      {...props}
      selectedArtifactPath={initialPath}
      onArtifactSelect={(path) => setSelectedArtifact(id, path)}
    />
  );
};

type ArtifactBrowserProps = {
  sections: { id: string; heading: ReactNode; sources: ArtifactBrowserSource[] }[];
  defaultSourceId: string;
  useAutoHeight?: boolean;
  getArtifactLink?: (sourceId: string, path: string) => string;
};

export const ArtifactBrowser = (props: ArtifactBrowserProps) => {
  const [linkedArtifact, setSelectedArtifact, revision] = useSelectedArtifactBySearchParam();
  const initialArtifact =
    !props.getArtifactLink &&
    props.sections.some(({ sources }) => sources.some(({ id }) => id === linkedArtifact?.sourceId))
      ? linkedArtifact
      : undefined;
  return (
    <ArtifactBrowserContent
      key={props.getArtifactLink ? undefined : revision}
      {...props}
      initialArtifact={initialArtifact}
      setSelectedArtifact={setSelectedArtifact}
    />
  );
};

const ArtifactBrowserContent = ({
  sections,
  defaultSourceId,
  useAutoHeight,
  getArtifactLink,
  initialArtifact,
  setSelectedArtifact,
}: ArtifactBrowserProps & {
  initialArtifact?: { sourceId: string; artifactPath: string };
  setSelectedArtifact: (sourceId: string, path: string) => void;
}) => {
  const { theme } = useDesignSystemTheme();
  const linkedSourceId = initialArtifact?.sourceId;
  const defaultPreviewSourceId = linkedSourceId ?? defaultSourceId;
  const [previewContainer, setPreviewContainer] = useState<HTMLDivElement | null>(null);
  const [activeSourceId, setActiveSourceId] = useState<string>();
  // Keep a visited source mounted so closing its tree preserves its expansion and preview.
  const [openSources, setOpenSources] = useState<Partial<Record<string, boolean>>>({});
  const isSourceOpen = (id: string) => openSources[id] ?? (id === defaultSourceId || id === linkedSourceId);

  const toggleSource = (id: string) => {
    const open = isSourceOpen(id);
    setOpenSources((current) => ({ [defaultSourceId]: true, ...current, [id]: !open }));
    setActiveSourceId((current) => current ?? defaultPreviewSourceId);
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
      <div
        css={{
          width: getArtifactLink ? '100%' : 260,
          flexShrink: 0,
          overflow: 'auto',
          borderRight: getArtifactLink ? undefined : `1px solid ${theme.colors.border}`,
        }}
      >
        {sections.map(({ id: sectionId, heading, sources }) => (
          <div key={sectionId} css={{ padding: theme.spacing.sm }}>
            <Typography.Text bold>{heading}</Typography.Text>
            {sources.map(({ id, name, artifactPageProps }) => (
              <div key={id}>
                <Button
                  componentId="mlflow.artifact-browser.source"
                  type="tertiary"
                  aria-expanded={isSourceOpen(id)}
                  icon={isSourceOpen(id) ? <ChevronDownIcon /> : <ChevronRightIcon />}
                  onClick={() => toggleSource(id)}
                  title={name}
                  css={{ maxWidth: '100%', '& > span:last-child': { minWidth: 0 } }}
                >
                  <Typography.Text ellipsis>{name}</Typography.Text>
                </Button>
                {(isSourceOpen(id) || id in openSources) && (
                  <div hidden={!isSourceOpen(id)} css={{ paddingLeft: theme.spacing.sm }}>
                    <ArtifactPage
                      {...artifactPageProps}
                      selectedArtifactPath={id === initialArtifact?.sourceId ? initialArtifact.artifactPath : undefined}
                      onArtifactSelect={
                        getArtifactLink
                          ? undefined
                          : (path) => {
                              setActiveSourceId(id);
                              setSelectedArtifact(id, path);
                            }
                      }
                      sourceView={{
                        previewContainer: (activeSourceId ?? defaultPreviewSourceId) === id ? previewContainer : null,
                        useRouteArtifactPath: !getArtifactLink && !initialArtifact && id === defaultSourceId,
                        getArtifactLink: getArtifactLink && ((path) => getArtifactLink(id, path)),
                      }}
                    />
                  </div>
                )}
              </div>
            ))}
          </div>
        ))}
      </div>
      {!getArtifactLink && (
        <div
          ref={setPreviewContainer}
          css={{ flex: 1, display: 'flex', flexDirection: 'column', minWidth: 400, overflow: 'hidden' }}
        />
      )}
    </div>
  );
};
