import { describe, expect, test } from '@jest/globals';
import { render, screen } from '@testing-library/react';
// eslint-disable-next-line no-restricted-imports
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import { Link } from './RoutingUtils';

const renderLink = (to: string) =>
  render(
    <MemoryRouter initialEntries={['/experiments/1']}>
      <Routes>
        <Route
          path="/experiments/:experimentId"
          element={
            <Link componentId="test.link" to={to}>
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
