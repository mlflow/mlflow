import { BASIC_FUNCTIONS } from '@a2ui/web_core/v0_9/basic_catalog';

// Functions a custom-view template may call. Templates are stored in experiment tags,
// so they are not trusted. The basic catalog's `openUrl` passes its argument to
// `window.open` without checking the URL scheme, and no custom-view component needs
// to open a window, so it is left out.
export const CUSTOM_VIEW_FUNCTIONS = BASIC_FUNCTIONS.filter((fn) => fn.name !== 'openUrl');
