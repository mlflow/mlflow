import { Avatar, useDesignSystemTheme } from '@databricks/design-system';
import type { AssessmentSource } from '../ModelTrace.types';
import { getSourceIcon } from './utils';

export const AssessmentSourceAvatar = ({ source, className }: { source: AssessmentSource; className?: string }) => {
  const { theme } = useDesignSystemTheme();
  const name = source.source_id?.trim();
  if (source.source_type === 'HUMAN' && name) {
    return (
      <span
        aria-hidden="true"
        css={{
          display: 'inline-flex',
          flexShrink: 0,
          '& abbr[title]': { textDecoration: 'none', cursor: 'inherit' },
        }}
      >
        <Avatar type="user" size="xxs" label={name} />
      </span>
    );
  }

  const SourceIcon = getSourceIcon(source);
  return <SourceIcon size={theme.typography.fontSizeSm} aria-hidden="true" className={className} />;
};
