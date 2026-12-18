/**
 * This file re-exports the appropriate package for routing based on the environment.
 *
 * Duplicate of mlflow/server/js/src/common/utils/RoutingUtils.tsx, because unfortunately
 * this package is located in web-shared and we can't directly access it from here.
 */
/* eslint-disable no-restricted-imports */
import type { ComponentProps } from 'react';
import React, { useCallback, useMemo } from 'react';
import {
  DesignSystemEventProviderAnalyticsEventTypes,
  DesignSystemEventProviderComponentTypes,
  useDesignSystemEventComponentCallbacks,
} from '@databricks/design-system';
/**
 * Import React Router V6 parts
 */
import {
  BrowserRouter,
  MemoryRouter,
  HashRouter,
  matchPath,
  generatePath,
  Navigate,
  Route,
  Outlet as OutletDirect,
  Link as LinkDirect,
  useNavigate as useNavigateDirect,
  useLocation as useLocationDirect,
  useParams as useParamsDirect,
  useSearchParams as useSearchParamsDirect,
  createHashRouter,
  RouterProvider,
  Routes,
  type To,
  type NavigateOptions,
  type Location,
  type NavigateFunction,
  type Params,
} from 'react-router-dom';

/**
 * Workspace utilities — minimal self-contained copies for web-shared.
 * These mirror the functions in mlflow/server/js/src/workspaces/utils/WorkspaceUtils.ts
 * and mlflow/server/js/src/common/utils/ServerFeaturesContext.tsx but cannot be imported
 * directly due to the web-shared package boundary.
 */

const WORKSPACE_STORAGE_KEY = 'mlflow.activeWorkspace';
const WORKSPACE_QUERY_PARAM = 'workspace';

/**
 * Get the currently active workspace from localStorage.
 * Mirrors getActiveWorkspace() from WorkspaceUtils.ts — uses the same storage key
 * that the main app writes to, so it reads the correct value at runtime.
 */
const getActiveWorkspace = (): string | null => {
  if (typeof window === 'undefined') {
    return null;
  }
  try {
    // eslint-disable-next-line @databricks/no-direct-storage -- OSS only use-case
    return window.localStorage.getItem(WORKSPACE_STORAGE_KEY);
  } catch {
    return null;
  }
};

const isAbsoluteUrl = (value: string) => /^[a-zA-Z][a-zA-Z\d+\-.]*:/.test(value);

// Duplicate of mlflow/server/js/src/common/utils/LinkTargetUtils.ts, which can't be imported across the
// web-shared package boundary. The router renders a `to` string that starts with a scheme verbatim as the
// anchor's `href`, so only `http:`, `https:` and `mailto:` URLs are accepted; refused values link to the
// root route instead. Browsers drop tabs and newlines anywhere in a URL and skip leading spaces and control
// characters before reading its scheme, so the check does the same.
const ALLOWED_URL_SCHEMES = new Set(['http', 'https', 'mailto']);
const REFUSED_LINK_TARGET_FALLBACK = '/';
const isAllowedLinkTarget = (to: string): boolean => {
  // eslint-disable-next-line no-control-regex
  const normalized = to.replace(/[\t\n\r]/g, '').replace(/^[\u0000-\u0020]+/, '');
  const scheme = /^([a-zA-Z][a-zA-Z\d+\-.]*):/.exec(normalized)?.[1];
  return scheme === undefined || ALLOWED_URL_SCHEMES.has(scheme.toLowerCase());
};

/**
 * Routes that never have workspace context. Root '/' is contextual.
 * Kept as an extension point for any future workspace-agnostic routes.
 */
const ALWAYS_GLOBAL_ROUTES: string[] = [];

/** Check if pathname is always global (workspace-agnostic). */
const isGlobalRoute = (pathname: string): boolean => {
  const normalizedPath = pathname.split('?')[0].split('#')[0];
  return ALWAYS_GLOBAL_ROUTES.some((route) => normalizedPath === route || normalizedPath.startsWith(route + '/'));
};

/** Add workspace query param to URL, preserving existing params and hash. */
const addWorkspaceQueryParam = (url: string, workspace: string): string => {
  const hashPrefix = url.startsWith('#') ? '#' : '';
  const urlWithoutHashPrefix = hashPrefix ? url.slice(1) : url;

  let pathname = urlWithoutHashPrefix;
  let existingQuery = '';
  let hashFragment = '';

  const hashIndex = pathname.indexOf('#');
  if (hashIndex >= 0) {
    hashFragment = pathname.slice(hashIndex);
    pathname = pathname.slice(0, hashIndex);
  }

  const queryIndex = pathname.indexOf('?');
  if (queryIndex >= 0) {
    existingQuery = pathname.slice(queryIndex + 1);
    pathname = pathname.slice(0, queryIndex);
  }

  const params = new URLSearchParams(existingQuery);
  params.set(WORKSPACE_QUERY_PARAM, workspace);

  return `${hashPrefix}${pathname}?${params.toString()}${hashFragment}`;
};

/** Remove workspace query param from URL. */
const removeWorkspaceQueryParam = (url: string): string => {
  const hashPrefix = url.startsWith('#') ? '#' : '';
  const urlWithoutHashPrefix = hashPrefix ? url.slice(1) : url;

  let pathname = urlWithoutHashPrefix;
  let existingQuery = '';
  let hashFragment = '';

  const hashIndex = pathname.indexOf('#');
  if (hashIndex >= 0) {
    hashFragment = pathname.slice(hashIndex);
    pathname = pathname.slice(0, hashIndex);
  }

  const queryIndex = pathname.indexOf('?');
  if (queryIndex >= 0) {
    existingQuery = pathname.slice(queryIndex + 1);
    pathname = pathname.slice(0, queryIndex);
  }

  const params = new URLSearchParams(existingQuery);
  params.delete(WORKSPACE_QUERY_PARAM);

  const queryString = params.toString();
  return `${hashPrefix}${pathname}${queryString ? '?' + queryString : ''}${hashFragment}`;
};

/**
 * Prefix route with workspace query param. Removes workspace from global routes.
 * Relative paths unchanged. Root '/' is contextual based on workspace param.
 */
const prefixRouteWithWorkspace = (to: string): string => {
  if (typeof to !== 'string' || to.length === 0) {
    return to;
  }

  if (isAbsoluteUrl(to)) {
    return to;
  }

  const hashPrefix = to.startsWith('#') ? '#' : '';
  const urlWithoutHashPrefix = hashPrefix ? to.slice(1) : to;

  const isAbsoluteNavigation = hashPrefix !== '' || urlWithoutHashPrefix.startsWith('/');
  if (!isAbsoluteNavigation) {
    return to;
  }

  let pathname = urlWithoutHashPrefix;
  let existingQuery = '';
  const hashIndex = pathname.indexOf('#');
  if (hashIndex >= 0) {
    pathname = pathname.slice(0, hashIndex);
  }
  const queryIndex = pathname.indexOf('?');
  if (queryIndex >= 0) {
    existingQuery = pathname.slice(queryIndex + 1);
    pathname = pathname.slice(0, queryIndex);
  }

  const existingParams = new URLSearchParams(existingQuery);
  const hasExplicitWorkspace = existingParams.has(WORKSPACE_QUERY_PARAM);

  if (isGlobalRoute(pathname || '/')) {
    return removeWorkspaceQueryParam(to);
  }

  if (hasExplicitWorkspace) {
    return to;
  }

  const workspace = getActiveWorkspace();
  if (!workspace) {
    return to;
  }

  return addWorkspaceQueryParam(to, workspace);
};

/**
 * Add workspace query param to a To object (used by Link/NavLink/navigate).
 * Handles both string and object forms of To.
 */
const prefixRouteWithWorkspaceForTo = (to: To): To => {
  // String form - delegate to prefixRouteWithWorkspace
  if (typeof to === 'string') {
    return prefixRouteWithWorkspace(to);
  }

  // Object form - need to handle pathname and search separately
  if (typeof to === 'object' && to !== null) {
    const pathname = 'pathname' in to ? to.pathname : undefined;

    if (typeof pathname !== 'string') {
      return to;
    }

    // Skip workspace param for global routes
    if (isGlobalRoute(pathname)) {
      // Remove workspace param if present in existing search
      if (to.search) {
        const params = new URLSearchParams(to.search);
        params.delete(WORKSPACE_QUERY_PARAM);
        const newSearch = params.toString();
        return {
          ...to,
          search: newSearch ? `?${newSearch}` : undefined,
        };
      }
      return to;
    }

    // Add workspace query param
    const workspace = getActiveWorkspace();
    if (!workspace) {
      return to;
    }

    // Merge workspace into existing search params
    const existingSearch = to.search || '';
    const params = new URLSearchParams(existingSearch.startsWith('?') ? existingSearch.slice(1) : existingSearch);
    params.set(WORKSPACE_QUERY_PARAM, workspace);

    return {
      ...to,
      search: `?${params.toString()}`,
    };
  }

  return to;
};

const useLocation = useLocationDirect;

const useSearchParams = useSearchParamsDirect;

const useParams = useParamsDirect;

type UseNavigateOptions = {
  bypassWorkspacePrefix?: boolean;
};

const useNavigate = (options: UseNavigateOptions = { bypassWorkspacePrefix: false }): NavigateFunction => {
  const { bypassWorkspacePrefix } = options;
  const navigate = useNavigateDirect();
  const wrappedNavigate = useCallback(
    (to: To | number, options?: NavigateOptions) => {
      if (typeof to === 'number') {
        navigate(to);
        return;
      }
      navigate(bypassWorkspacePrefix ? to : prefixRouteWithWorkspaceForTo(to), options);
    },
    [navigate, bypassWorkspacePrefix],
  );

  return wrappedNavigate as NavigateFunction;
};

const Outlet = OutletDirect;

const Link = React.forwardRef<
  HTMLAnchorElement,
  ComponentProps<typeof LinkDirect> & { disableWorkspacePrefix?: boolean; componentId: string }
>(function Link(props, ref) {
  const { to: requestedTo, disableWorkspacePrefix, componentId, onClick, ...rest } = props;
  const to =
    typeof requestedTo === 'string' && !isAllowedLinkTarget(requestedTo) ? REFUSED_LINK_TARGET_FALLBACK : requestedTo;
  const finalTo = disableWorkspacePrefix ? to : prefixRouteWithWorkspaceForTo(to);
  const events = useMemo(() => [DesignSystemEventProviderAnalyticsEventTypes.OnClick], []);
  const eventContext = useDesignSystemEventComponentCallbacks({
    componentType: DesignSystemEventProviderComponentTypes.Button,
    componentId,
    analyticsEvents: events,
  });

  const handleClick = useCallback(
    (e: React.MouseEvent<HTMLAnchorElement>) => {
      eventContext?.onClick(e);
      onClick?.(e);
    },
    [eventContext, onClick],
  );

  return <LinkDirect ref={ref} to={finalTo} onClick={handleClick} {...rest} />;
});

export {
  // React Router V6 API exports
  BrowserRouter,
  MemoryRouter,
  HashRouter,
  Link,
  useNavigate,
  useLocation,
  useParams,
  useSearchParams,
  generatePath,
  matchPath,
  Navigate,
  Route,
  Routes,
  Outlet,

  // Exports used to build hash-based data router
  createHashRouter,
  RouterProvider,
};

export const createLazyRouteElement = (
  // Load the module's default export and turn it into React Element
  componentLoader: () => Promise<{ default: React.ComponentType<React.PropsWithChildren<any>> }>,
  // eslint-disable-next-line @databricks/react-lazy-only-at-top-level
) => React.createElement(React.lazy(componentLoader));
export const createRouteElement = (component: React.ComponentType<React.PropsWithChildren<any>>) =>
  React.createElement(component);

export type { Location, NavigateFunction, Params, To, NavigateOptions };
