import { describe, expect, test } from '@jest/globals';
import { act, render, screen } from '@testing-library/react';
import {
  createHashRouter,
  Link,
  MemoryRouter,
  Route,
  RouterProvider,
  Routes,
  useNavigate,
  type NavigateFunction,
} from './RoutingUtils';

const renderLink = (to: string, props: { disableWorkspacePrefix?: boolean } = {}) =>
  render(
    <MemoryRouter initialEntries={['/experiments/1']}>
      <Routes>
        <Route
          path="/experiments/:experimentId"
          element={
            <Link componentId="test.link" to={to} {...props}>
              link
            </Link>
          }
        />
      </Routes>
    </MemoryRouter>,
  );

describe('Link', () => {
  test.each([
    // eslint-disable-next-line no-script-url
    'javascript:alert(1)',
    ' JavaScript:alert(1)',
    'java\tscript:alert(1)',
    'data:text/html,<p>hi</p>',
    'vbscript:msgbox(1)',
  ])('links to the root route instead of %j', (to) => {
    renderLink(to);
    expect(screen.getByRole('link', { name: 'link' })).toHaveAttribute('href', '/');
  });

  test('links to the root route instead of a refused value when workspace prefixing is disabled', () => {
    // eslint-disable-next-line no-script-url
    renderLink('javascript:alert(1)', { disableWorkspacePrefix: true });
    expect(screen.getByRole('link', { name: 'link' })).toHaveAttribute('href', '/');
  });

  test.each([
    ['https://mlflow.org/docs/latest/', 'https://mlflow.org/docs/latest/'],
    ['http://localhost:5000/', 'http://localhost:5000/'],
    ['mailto:someone@example.com', 'mailto:someone@example.com'],
    ['/models/m?tab=versions', '/models/m?tab=versions'],
    ['runs/abc', '/experiments/1/runs/abc'],
    ['../models', '/models'],
  ])('keeps %j', (to, expectedHref) => {
    renderLink(to);
    expect(screen.getByRole('link', { name: 'link' })).toHaveAttribute('href', expectedHref);
  });

  test('keeps the object form of `to`', () => {
    render(
      <MemoryRouter>
        <Link componentId="test.link" to={{ pathname: '/models/m', search: '?tab=versions' }}>
          link
        </Link>
      </MemoryRouter>,
    );
    expect(screen.getByRole('link', { name: 'link' })).toHaveAttribute('href', '/models/m?tab=versions');
  });
});

describe('useNavigate', () => {
  test('keeps navigation in the hash router when given a string with a scheme', () => {
    let navigate: NavigateFunction;
    const Probe = () => {
      navigate = useNavigate();
      return null;
    };
    window.location.hash = '#/experiments/1';
    const router = createHashRouter([{ path: '*', element: <Probe /> }]);
    render(<RouterProvider router={router} />);

    // eslint-disable-next-line no-script-url
    act(() => navigate('javascript:alert(1)'));

    // The router parses the string as a URL and pushes only its path onto the hash history, so the
    // page stays on the same document instead of loading the `javascript:` URL.
    expect(router.state.location.pathname).toBe('alert(1)');
    expect(window.location.href).toBe('http://localhost/#alert(1)');
  });
});
