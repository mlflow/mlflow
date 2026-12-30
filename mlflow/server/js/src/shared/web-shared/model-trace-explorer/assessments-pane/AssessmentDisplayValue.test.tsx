import { describe, it, expect } from '@jest/globals';
import { render, screen } from '@testing-library/react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { AssessmentDisplayValue } from './AssessmentDisplayValue';

const renderValue = (jsonValue: string) =>
  render(
    <DesignSystemProvider>
      <IntlProvider locale="en">
        <AssessmentDisplayValue jsonValue={jsonValue} />
      </IntlProvider>
    </DesignSystemProvider>,
  );

describe('AssessmentDisplayValue', () => {
  it.each([
    ['"pass"', 'Pass'],
    ['"PASS"', 'Pass'],
    ['"FAIL"', 'Fail'],
    ['"YES"', 'Yes'],
    ['"NO"', 'No'],
    ['"TRUE"', 'True'],
  ])('renders %s with the known %s label', (jsonValue, label) => {
    renderValue(jsonValue);
    expect(screen.getByText(label)).toBeInTheDocument();
  });

  it('renders other strings as-is', () => {
    renderValue('"Partially"');
    expect(screen.getByText('Partially')).toBeInTheDocument();
  });
});
