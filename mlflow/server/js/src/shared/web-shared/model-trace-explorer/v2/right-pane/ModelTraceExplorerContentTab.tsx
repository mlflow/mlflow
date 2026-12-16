import { ModelTraceExplorerDefaultSpanView } from './ModelTraceExplorerDefaultSpanView';
import type { ModelTrace, ModelTraceSpanNode, SearchMatch } from '../ModelTrace.types';
import { useModelTraceExplorerPreferences } from '../ModelTraceExplorerPreferencesContext';

export function ModelTraceExplorerContentTab({
  activeSpan,
  modelTraceInfo,
  className,
  searchFilter,
  activeMatch,
}: {
  activeSpan: ModelTraceSpanNode | undefined;
  modelTraceInfo?: ModelTrace['info'];
  className?: string;
  searchFilter: string;
  activeMatch: SearchMatch | null;
}): React.ReactElement | null {
  const { renderMode } = useModelTraceExplorerPreferences();

  return (
    <div
      css={{
        overflowY: 'auto',
      }}
      className={className}
      data-testid="model-trace-explorer-content-tab"
    >
      <ModelTraceExplorerDefaultSpanView
        key={renderMode}
        activeSpan={activeSpan}
        modelTraceInfo={modelTraceInfo}
        className={className}
        searchFilter={searchFilter}
        activeMatch={activeMatch}
        defaultRenderMode={renderMode}
      />
    </div>
  );
}
