import { describe, expect, it } from '@jest/globals';
import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { render } from '@databricks/web-shared/test-utils/render';
import { useContext } from 'react';

import { ModelTraceExplorerAttributesTab } from './ModelTraceExplorerAttributesTab';
import { ModelTraceExplorerViewStateContext } from '../ModelTraceExplorerViewStateContext';
import { MOCK_CHAT_SPAN } from '../../ModelTraceExplorer.test-utils';

describe('attribute payload reuse', () => {
  it.each(['toString', 'constructor', '__proto__'])(
    'preserves a comparison attribute named %s missing on the other side',
    (key) => {
      const attributes = Object.fromEntries([[key, 'own attribute value']]);
      const Comparison = ({ children }: { children: React.ReactNode }) => {
        const state = useContext(ModelTraceExplorerViewStateContext);
        return (
          <ModelTraceExplorerViewStateContext.Provider
            value={{
              ...state,
              selectedComparisonNode: { ...MOCK_CHAT_SPAN, attributes: {} },
              selectedNodeComparisonRole: 'baseline',
            }}
          >
            {children}
          </ModelTraceExplorerViewStateContext.Provider>
        );
      };
      const { container } = render(
        <IntlProvider locale="en">
          <DesignSystemProvider>
            <Comparison>
              <ModelTraceExplorerAttributesTab
                activeSpan={{ ...MOCK_CHAT_SPAN, attributes }}
                searchFilter=""
                activeMatch={null}
              />
            </Comparison>
          </DesignSystemProvider>
        </IntlProvider>,
      );
      expect(container).toHaveTextContent(key);
      expect(container).toHaveTextContent('own attribute value');
    },
  );
});
