import { AgentPluginSourceType } from '../types';

export const TYPEAHEAD_FILTER_WIDTH = 200;

export const ALL_VALUE = 'all';
export const SEARCH_FILTER_WIDTH = 240;
export const SOURCE_FILTER_WIDTH = 180;
export const AGENT_PLUGIN_CATALOG_SOURCE_TYPE_OPTIONS: AgentPluginSourceType[] = Object.values(
  AgentPluginSourceType,
) as Array<AgentPluginSourceType>;
export const EMPTY_MEMBER_NAMES: string[] = [];
export const emptyValuePlaceholder = '—';
