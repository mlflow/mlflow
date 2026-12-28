import { DesignSystemProvider } from '@databricks/design-system';
import { describe, expect, test } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import { AssessmentSourceAvatar } from './AssessmentSourceAvatar';

describe('AssessmentSourceAvatar', () => {
  test('renders an initials avatar for a named human source', () => {
    render(
      <DesignSystemProvider>
        <AssessmentSourceAvatar source={{ source_type: 'HUMAN', source_id: 'Avery Chen' }} />
      </DesignSystemProvider>,
    );
    expect(screen.getByTitle('Avery Chen')).toHaveTextContent(/^A$/);
  });

  test.each([
    { source_type: 'CODE', source_id: 'Text scorer' },
    { source_type: 'HUMAN', source_id: ' ' },
  ] as const)('keeps the source icon for %p', (source) => {
    render(
      <DesignSystemProvider>
        <AssessmentSourceAvatar source={source} />
      </DesignSystemProvider>,
    );
    expect(screen.queryByTitle(source.source_id)).not.toBeInTheDocument();
  });
});
