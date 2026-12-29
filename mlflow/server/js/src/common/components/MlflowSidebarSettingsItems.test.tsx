import { describe, test, expect } from '@jest/globals';
import { screen } from '@testing-library/react';
import { MlflowSidebarSettingsItems } from './MlflowSidebarSettingsItems';
import { MemoryRouter } from '../utils/RoutingUtils';
import { renderWithDesignSystem } from '../utils/TestUtils.react18';

const renderSettingsItemsAt = (path: string) =>
  renderWithDesignSystem(
    <MemoryRouter initialEntries={[path]}>
      <MlflowSidebarSettingsItems collapsed={false} />
    </MemoryRouter>,
  );

describe('MlflowSidebarSettingsItems', () => {
  test('back link returns to the in-app path given in returnTo', () => {
    const returnTo = '/experiments/123/settings?tab=general';
    renderSettingsItemsAt(`/settings/general?returnTo=${encodeURIComponent(returnTo)}`);

    expect(screen.getByRole('link', { name: 'Settings' })).toHaveAttribute('href', returnTo);
    expect(screen.getByRole('link', { name: 'General' })).toHaveAttribute(
      'href',
      `/settings/general?returnTo=${encodeURIComponent(returnTo)}`,
    );
  });

  test('back link falls back to the home page without returnTo', () => {
    renderSettingsItemsAt('/settings/general');

    expect(screen.getByRole('link', { name: 'Settings' })).toHaveAttribute('href', '/');
  });

  test.each([
    // eslint-disable-next-line no-script-url
    'javascript:alert(1)',
    ' JavaScript:alert(1)',
    'data:text/html,<p>hi</p>',
    'https://example.com/',
    '//example.com/',
    '/\\example.com/',
    '/\t/example.com/',
    'experiments/123',
  ])('back link ignores returnTo %j that is not an in-app path', (returnTo) => {
    renderSettingsItemsAt(`/settings/general?returnTo=${encodeURIComponent(returnTo)}`);

    expect(screen.getByRole('link', { name: 'Settings' })).toHaveAttribute('href', '/');
    expect(screen.getByRole('link', { name: 'General' })).toHaveAttribute('href', '/settings/general');
  });
});
