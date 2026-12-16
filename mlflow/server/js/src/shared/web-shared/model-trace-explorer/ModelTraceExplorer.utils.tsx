import {
  isNil,
  once,
  omitBy,
  mapValues,
  isArray,
  isString,
  isNumber,
  isBoolean,
  escapeRegExp,
  map,
  every,
  has,
  compact,
  keyBy,
  isObject,
  isEmpty,
} from 'lodash';

import { useMemo } from 'react';

import { copyModelTraceSpanNode } from './copyModelTraceSpanNode';

import type {
  SearchMatch,
  ModelTrace,
  ModelTraceSpan,
  ModelTraceSpanNode,
  ModelTraceChatMessage,
  ModelTraceChatResponse,
  ModelTraceChatInput,
  ModelTraceToolCall,
  ModelTraceChatTool,
  ModelTraceChatToolParamProperty,
  RawModelTraceChatMessage,
  ModelTraceContentType,
  SpanFilterState,
  ModelTraceSpanV4,
  ModelTraceSpanV3,
  ModelTraceSpanV2,
  ModelTraceInfoV3,
  Assessment,
  RetrieverDocument,
  ModelTraceEvent,
  ModelTraceLocation,
  ModelTraceInputAudio,
  ModelTraceSpanLink,
} from './ModelTrace.types';
import {
  ModelSpanType,
  ModelIconType,
  MLFLOW_TRACE_SCHEMA_VERSION_KEY,
  SpanLogLevel,
  type SpanCostInfo,
} from './ModelTrace.types';
import { ModelTraceExplorerIcon } from './ModelTraceExplorerIcon';
import { parseJSONSafe } from './TagUtils';
import { mayBeJsonText } from './attributeJson';
import { normalizeAnthropicChatInput, normalizeAnthropicChatOutput } from './chat-utils/anthropic';
import { normalizeAutogenChatInput, normalizeAutogenChatOutput } from './chat-utils/autogen';
import { normalizeBedrockChatInput, normalizeBedrockChatOutput } from './chat-utils/bedrock';
import { normalizeGeminiChatInput, normalizeGeminiChatOutput } from './chat-utils/gemini';
import {
  normalizeOpenAIChatInput,
  normalizeOpenAIChatResponse,
  normalizeOpenAIResponsesInput,
  normalizeOpenAIResponsesOutput,
  normalizeOpenAIAgentInput,
  normalizeOpenAIAgentOutput,
  normalizeOpenAIResponsesStreamingOutput,
} from './chat-utils/openai';
import { normalizeLangchainChatInput, normalizeLangchainChatResult } from './chat-utils/langchain';
import { normalizeLlamaIndexChatInput, normalizeLlamaIndexChatResponse } from './chat-utils/llamaindex';
import { normalizeDspyChatInput, normalizeDspyChatOutput } from './chat-utils/dspy';
import { normalizeVercelAIChatInput, normalizeVercelAIChatOutput } from './chat-utils/vercelai';
import { isOtelGenAIChatMessage, normalizeOtelGenAIChatMessage } from './chat-utils/otel';
import { normalizePydanticAIChatInput, normalizePydanticAIChatOutput } from './chat-utils/pydanticai';
import { getTimelineTreeNodesList, isNodeImportant } from './timeline-tree/TimelineTree.utils';
import {
  decodeOtelAnyValue,
  getExperimentIdFromTraceLocation,
  getSpanAttribute,
  isOtelAnyValue,
} from '../genai-traces-table/utils/TraceUtils';
import Utils from '../../../common/utils/Utils';
import { normalizeMistralChatInput, normalizeMistralChatOutput } from './chat-utils/mistral';
import {
  normalizeVoltAgentChatInput,
  normalizeVoltAgentChatOutput,
  synthesizeVoltAgentChatMessages,
} from './chat-utils/voltagent';
import {
  ASSESSMENT_SESSION_METADATA_KEY,
  CHUNK_INDEX_KEY,
  COST_METADATA_KEY,
  MLFLOW_SPAN_OUTPUT_KEY,
  SPAN_ATTRIBUTE_COST_KEY,
  SPAN_ATTRIBUTE_LINKED_GATEWAY_TRACE_ID_KEY,
  SPAN_ATTRIBUTE_MODEL_KEY,
  TOKEN_USAGE_METADATA_KEY,
} from './constants';
import { getExperimentPageTracesTabRoute } from './routes';

export const FETCH_TRACE_INFO_QUERY_KEY = 'model-trace-info-v3';

export const displayErrorNotification = (errorMessage: string) => {
  Utils.displayGlobalErrorNotification(errorMessage);
};

export const displaySuccessNotification = (successMessage: string) => {
  Utils.displayGlobalInfoNotification(successMessage);
};

export function getIconTypeForSpan(spanType: ModelSpanType | string): ModelIconType {
  switch (spanType) {
    case ModelSpanType.LLM:
      return ModelIconType.MODELS;
    case ModelSpanType.CHAIN:
      return ModelIconType.CHAIN;
    case ModelSpanType.AGENT:
      return ModelIconType.AGENT;
    case ModelSpanType.TOOL:
      return ModelIconType.WRENCH;
    case ModelSpanType.CHAT_MODEL:
      return ModelIconType.MODELS;
    case ModelSpanType.RETRIEVER:
      return ModelIconType.SEARCH;
    case ModelSpanType.PARSER:
      return ModelIconType.CODE;
    case ModelSpanType.EMBEDDING:
      return ModelIconType.NUMBERS;
    case ModelSpanType.RERANKER:
      return ModelIconType.SORT;
    case ModelSpanType.MEMORY:
      return ModelIconType.SAVE;
    case ModelSpanType.FUNCTION:
      return ModelIconType.FUNCTION;
    case ModelSpanType.UNKNOWN:
      return ModelIconType.UNKNOWN;
    default:
      return ModelIconType.FUNCTION;
  }
}

export function getDisplayNameForSpanType(spanType: ModelSpanType | string): string {
  switch (spanType) {
    case ModelSpanType.LLM:
      return 'LLM';
    case ModelSpanType.CHAIN:
      return 'Chain';
    case ModelSpanType.AGENT:
      return 'Agent';
    case ModelSpanType.TOOL:
      return 'Tool';
    case ModelSpanType.CHAT_MODEL:
      return 'Chat model';
    case ModelSpanType.RETRIEVER:
      return 'Retriever';
    case ModelSpanType.PARSER:
      return 'Parser';
    case ModelSpanType.EMBEDDING:
      return 'Embedding';
    case ModelSpanType.RERANKER:
      return 'Reranker';
    case ModelSpanType.MEMORY:
      return 'Memory';
    case ModelSpanType.FUNCTION:
      return 'Function';
    case ModelSpanType.UNKNOWN:
      return 'Unknown';
    default:
      return spanType;
  }
}

export function tryDeserializeAttribute(value: unknown): any {
  if (!mayBeJsonText(value)) {
    return value;
  }
  try {
    const parsed = JSON.parse(value);
    // Guard against precision loss for a top-level integer-literal value (e.g. an int64-range
    // ID like "2051281657916407550"): anything outside the safe-integer range has already been
    // rounded by `JSON.parse`, so keep the original string instead of the corrupted number.
    // Re-stringifying is not a sufficient check — JS prints the shortest text that round-trips
    // to the same double, so a rounded value like `1000000000000000100` (stored as
    // ...0128) reproduces its input text exactly. This matches the `Number.isSafeInteger`
    // policy in `decodeOtelAnyValue`. Only integer literals are checked — floats like "1.0" or
    // "1e-05" deserialize losslessly and are left alone. Numbers nested inside a JSON-encoded
    // attribute value (e.g. `mlflow.spanInputs`) are out of scope here and can still lose
    // precision. The text is trimmed before matching because `JSON.parse` accepts surrounding
    // whitespace; the untrimmed original is what gets returned.
    if (typeof parsed === 'number' && /^-?\d+$/.test(value.trim()) && !Number.isSafeInteger(parsed)) {
      return value;
    }
    return parsed;
  } catch (e) {
    return value;
  }
}

export const SPAN_LOG_LEVEL_ATTRIBUTE_KEY = 'mlflow.spanLogLevel';

// Normalize the raw `mlflow.spanLogLevel` attribute value to a SpanLogLevel.
// The wire shape varies by endpoint:
//   - artifact endpoint: JSON-stringified int (e.g. "30")
//   - V3 traces/get + V4 OTLP: int_value extracted as a JS number (e.g. 30)
// Returns undefined when the attribute is absent or the value is not numeric.
export const parseSpanLogLevel = (raw: unknown): SpanLogLevel | undefined => {
  if (raw === undefined || raw === null) return undefined;
  const parsed = typeof raw === 'number' ? raw : tryDeserializeAttribute(String(raw));
  return typeof parsed === 'number' ? (parsed as SpanLogLevel) : undefined;
};

// Returns the span's classified severity. Spans without an explicit level are
// treated as DEBUG so that pre-feature traces (no `mlflow.spanLogLevel`
// attribute) and spans from third-party tracers that don't yet stamp a level
// remain visible at the default threshold and don't disappear unexpectedly
// when a user bumps the threshold.
export const getSpanLogLevel = (node: ModelTraceSpanNode): SpanLogLevel => {
  return node.logLevel ?? SpanLogLevel.DEBUG;
};

export const getMatchesFromEvent = (span: ModelTraceSpanNode, searchFilter: string): SearchMatch[] => {
  const events = span.events;
  if (!events) {
    return [];
  }

  const matches: SearchMatch[] = [];
  events.forEach((event, index) => {
    const attributes = event.attributes;

    if (!attributes) {
      return;
    }

    Object.keys(attributes).forEach((attribute) => {
      const isKeyMatch = attribute.toLowerCase().includes(searchFilter);
      const key = getEventAttributeKey(event.name, index, attribute);

      if (isKeyMatch) {
        matches.push({
          span,
          section: 'events',
          key,
          isKeyMatch: true,
          matchIndex: 0,
        });
      }

      // event values can be arbitrary JSON
      const value = JSON.stringify(attributes[attribute]).toLowerCase();
      const numValueMatches = value.split(searchFilter).length - 1;
      for (let i = 0; i < numValueMatches; i++) {
        matches.push({
          span,
          section: 'events',
          key,
          isKeyMatch: false,
          matchIndex: i,
        });
      }
    });
  });

  return matches;
};

export const getLinkFieldKey = (index: number, field: string): string => {
  return `link-${index}-${field}`;
};

const getMatchesFromLinks = (span: ModelTraceSpanNode, searchFilter: string): SearchMatch[] => {
  const links = span.links;
  if (!links) {
    return [];
  }

  const matches: SearchMatch[] = [];
  links.forEach((link, index) => {
    const attributes = link.attributes;
    if (!attributes || Object.keys(attributes).length === 0) return;

    Object.entries(attributes).forEach(([attrKey, attrValue]) => {
      const key = getLinkFieldKey(index, attrKey);
      const isKeyMatch = attrKey.toLowerCase().includes(searchFilter);
      if (isKeyMatch) {
        matches.push({ span, section: 'links', key, isKeyMatch: true, matchIndex: 0 });
      }

      const value = JSON.stringify(attrValue, null, 2).toLowerCase();
      const numValueMatches = value.split(searchFilter).length - 1;
      for (let i = 0; i < numValueMatches; i++) {
        matches.push({ span, section: 'links', key, isKeyMatch: false, matchIndex: i });
      }
    });
  });

  return matches;
};

/**
 * This function extracts all the matches from a span based on the search filter,
 * and appends some necessary metadata that is necessary for the jump-to-search
 * function.
 */
export const getMatchesFromSpan = (span: ModelTraceSpanNode, searchFilter: string): SearchMatch[] => {
  // if search filter is empty, don't generate matches
  // because there will be nothing to highlight anyway
  if (!searchFilter) {
    return [];
  }

  const matches: SearchMatch[] = [];

  const sections = {
    inputs: span?.inputs,
    outputs: span?.outputs,
    attributes: span?.attributes,
    events: span?.events,
    links: span?.links,
  };

  map(sections, (section: any, label: 'inputs' | 'outputs' | 'attributes' | 'events' | 'links') => {
    if (label === 'events') {
      for (const match of getMatchesFromEvent(span, searchFilter)) {
        matches.push(match);
      }
      return;
    }
    if (label === 'links') {
      for (const match of getMatchesFromLinks(span, searchFilter)) {
        matches.push(match);
      }
      return;
    }

    const sectionList = createListFromObject(section);
    sectionList.forEach((item) => {
      // NOTE: this ignores the fact that there might be multiple matches in a key
      // for example, if the key is "aaaaa", and the search filter is "a". However,
      // implementing support for this case would make the code needlessly complex.
      // If we receive feedback that this is a problem, we can revisit this.
      const isKeyMatch = item.key.toLowerCase().includes(searchFilter);
      if (isKeyMatch) {
        matches.push({
          span: span,
          section: label,
          key: item.key,
          isKeyMatch: true,
          matchIndex: 0,
        });
      }

      const numValueMatches = item.value.toLowerCase().split(searchFilter).length - 1;
      for (let i = 0; i < numValueMatches; i++) {
        matches.push({
          span: span,
          section: label,
          key: item.key,
          isKeyMatch: false,
          matchIndex: i,
        });
      }
    });
  });
  return matches;
};

export function searchTree(
  rootNode: ModelTraceSpanNode,
  searchFilter: string,
  spanFilterState: SpanFilterState,
): {
  filteredTreeNodes: ModelTraceSpanNode[];
  matches: SearchMatch[];
} {
  const searchFilterLowercased = searchFilter.toLowerCase().trim();
  const allSpanTypesSelected = Object.values(spanFilterState.spanTypeDisplayState).every(
    (shouldDisplay) => shouldDisplay,
  );
  // if there is no search filter, all span types are selected, and the log-level
  // threshold is at the lowest level (DEBUG), no filtering is needed.
  const logLevelThresholdAtMin = spanFilterState.minLogLevel === SpanLogLevel.DEBUG;
  if (searchFilterLowercased === '' && allSpanTypesSelected && logLevelThresholdAtMin) {
    return {
      filteredTreeNodes: [rootNode],
      matches: [],
    };
  }

  // A span tree can be deeper and wider than the JS call stack allows, so recursing
  // here exhausted the stack on large traces and took down the whole panel.
  // Walk iteratively instead, resolving every child before the parent that consumes it.
  type SearchTreeEntry = {
    filteredTreeNodes: ModelTraceSpanNode[];
    // this span's own matches only. Accumulating each subtree's matches here instead
    // retains O(spans^2) entries on a deep trace, which just trades the stack overflow
    // for an out-of-memory -- the full list is assembled in one pass at the end.
    ownMatches: SearchMatch[];
  };

  const postOrder: ModelTraceSpanNode[] = [];
  const visited = new Set<ModelTraceSpanNode>();
  const pending: ModelTraceSpanNode[] = [rootNode];
  while (pending.length > 0) {
    const node = pending.pop();
    // `visited` also stops a malformed trace whose spans form a cycle from looping forever
    if (!node || visited.has(node)) {
      continue;
    }
    visited.add(node);
    postOrder.push(node);
    for (const child of node.children ?? []) {
      pending.push(child);
    }
  }
  // parents were emitted before their children, so reversing yields post-order
  postOrder.reverse();

  const entriesByNode = new Map<ModelTraceSpanNode, SearchTreeEntry>();

  for (const node of postOrder) {
    const filteredChildren: ModelTraceSpanNode[] = [];

    for (const child of node.children ?? []) {
      const childEntry = entriesByNode.get(child);
      if (!childEntry) {
        continue;
      }
      // appended element-wise rather than with push(...spread), which passes every
      // entry as a call argument and throws once a subtree accumulates enough of them
      for (const childNode of childEntry.filteredTreeNodes) {
        filteredChildren.push(childNode);
      }
    }

    const spanName = typeof node.title === 'string' ? node.title.toLowerCase() : '';
    const spanMatches = getMatchesFromSpan(node, searchFilterLowercased);

    // check if the span passes the text, type, and log-level filters
    const nodeMatchesSearch = spanMatches.length > 0 || spanName.includes(searchFilterLowercased);
    const spanTypeIsDisplayed = node.type ? spanFilterState.spanTypeDisplayState[node.type] : true;
    const spanPassesLogLevel = getSpanLogLevel(node) >= spanFilterState.minLogLevel;
    const nodePassesSpanFilters = nodeMatchesSearch && spanTypeIsDisplayed && spanPassesLogLevel;

    const hasMatchingChild = filteredChildren.length > 0;
    const hasException = getSpanExceptionCount(node) > 0;

    const nodeShouldBeDisplayed =
      nodePassesSpanFilters ||
      // the `showParents` and `showExceptions` flags override the
      // search filters, so we always show the node if they pass
      (spanFilterState.showParents && hasMatchingChild) ||
      (spanFilterState.showExceptions && hasException);

    entriesByNode.set(
      node,
      nodeShouldBeDisplayed
        ? { filteredTreeNodes: [copyModelTraceSpanNode(node, { children: filteredChildren })], ownMatches: spanMatches }
        : // otherwise cut the span out of the tree by returning the children directly
          { filteredTreeNodes: filteredChildren, ownMatches: [] },
    );
  }

  // a span's own matches precede its children's, so walk the tree in pre-order to
  // concatenate them in the same order the recursive implementation produced
  const matches: SearchMatch[] = [];
  const collected = new Set<ModelTraceSpanNode>();
  const toCollect: ModelTraceSpanNode[] = [rootNode];
  while (toCollect.length > 0) {
    const node = toCollect.pop();
    if (!node || collected.has(node)) {
      continue;
    }
    collected.add(node);
    for (const match of entriesByNode.get(node)?.ownMatches ?? []) {
      matches.push(match);
    }
    const children = node.children ?? [];
    // pushed in reverse so siblings pop in their original order
    for (let i = children.length - 1; i >= 0; i--) {
      toCollect.push(children[i]);
    }
  }

  return { filteredTreeNodes: entriesByNode.get(rootNode)?.filteredTreeNodes ?? [], matches };
}

export function searchTreeBySpanId(
  rootNode: ModelTraceSpanNode | null,
  selectedSpanId?: string,
): ModelTraceSpanNode | undefined {
  if (isNil(selectedSpanId) || isNil(rootNode)) {
    return undefined;
  }

  if (rootNode.key === selectedSpanId) {
    return rootNode;
  }

  const children = rootNode.children ?? [];
  for (const child of children) {
    const matchedNode = searchTreeBySpanId(child, selectedSpanId);
    if (matchedNode) {
      return matchedNode;
    }
  }

  return undefined;
}

/**
 * Drops the leading output messages that repeat the trailing input messages. This covers
 * frameworks that echo the whole input as a prefix of the output (e.g. LangGraph state) as
 * well as those that only repeat the last turn (e.g. PydanticAI's new_messages()).
 */
export const removeOverlappingInputMessages = (
  outputMessages: ModelTraceChatMessage[],
  inputMessages: ModelTraceChatMessage[],
): ModelTraceChatMessage[] => {
  const maxOverlap = Math.min(outputMessages.length, inputMessages.length);
  for (let overlap = maxOverlap; overlap > 0; overlap--) {
    const inputTail = inputMessages.slice(inputMessages.length - overlap);
    const matches = inputTail.every(
      (message, index) => JSON.stringify(message) === JSON.stringify(outputMessages[index]),
    );
    if (matches) {
      return outputMessages.slice(overlap);
    }
  }
  return outputMessages;
};

/**
 * Agent-level system prompts (e.g. PydanticAI `Agent(system_prompt=...)`) are recorded only in
 * the first model request, which is part of the run's new messages rather than the inputs.
 * Move such leading system messages ahead of the input transcript so the conversation reads in
 * order and the overlap with the outputs lines up.
 */
export const hoistLeadingSystemMessages = (
  inputMessages: ModelTraceChatMessage[],
  outputMessages: ModelTraceChatMessage[],
): ModelTraceChatMessage[] => {
  if (inputMessages.some((message) => message.role === 'system')) {
    return inputMessages;
  }
  const leadingSystemMessages: ModelTraceChatMessage[] = [];
  for (const message of outputMessages) {
    if (message.role !== 'system') {
      break;
    }
    leadingSystemMessages.push(message);
  }
  return leadingSystemMessages.length > 0 ? leadingSystemMessages.concat(inputMessages) : inputMessages;
};

const getChatMessagesFromSpan = (
  messagesAttributeValue: any,
  getInputs: () => any,
  getOutputs: () => any,
  messageFormat?: string,
  children?: ModelTraceSpanNode[],
): ModelTraceChatMessage[] | undefined => {
  // if the `mlflow.chat.messages` attribute is provided
  // and in the correct format, return it as-is
  // we allow content type to be content part list for the `mlflow.chat.messages` attribute
  if (Array.isArray(messagesAttributeValue) && messagesAttributeValue.every(isRawModelTraceChatMessage)) {
    return compact(messagesAttributeValue.map(prettyPrintChatMessage));
  }

  // otherwise, attempt to parse messages from inputs and outputs
  // this is to support rich rendering for older versions of MLflow
  // before the `mlflow.chat.messages` attribute was introduced
  const inputs = getInputs();
  const outputs = getOutputs();
  const messagesFromInputs = normalizeConversation(inputs, messageFormat) ?? [];
  const messagesFromOutputs = normalizeConversation(outputs, messageFormat) ?? [];

  // PydanticAI's new_messages() starts with the user prompt that the inputs already end with,
  // so drop that overlap before joining the two halves of the conversation.
  if (messageFormat === 'pydantic_ai' && messagesFromOutputs.length > 0) {
    const inputMessages = hoistLeadingSystemMessages(messagesFromInputs, messagesFromOutputs);
    return inputMessages.concat(removeOverlappingInputMessages(messagesFromOutputs, inputMessages));
  }

  // For VoltAgent format, synthesize messages from child spans (tool executions)
  // This is necessary because VoltAgent stores tool calls as child TOOL spans
  // rather than inline in the messages array
  if (messageFormat === 'voltagent' && children && children.length > 0) {
    const synthesizedMessages = synthesizeVoltAgentChatMessages(inputs, outputs, children);
    if (synthesizedMessages && synthesizedMessages.length > 0) {
      return synthesizedMessages;
    }
  }

  // When the output is a plain string and inputs parsed as chat messages,
  // wrap the output as an assistant message so the chat UI can render.
  if (messagesFromInputs.length > 0 && messagesFromOutputs.length === 0 && typeof outputs === 'string') {
    return messagesFromInputs.concat([{ role: 'assistant', content: outputs }]);
  }

  // when either input or output is not chat messages, we do not set the chat message field.
  if (messagesFromInputs.length === 0 || messagesFromOutputs.length === 0) {
    return undefined;
  }

  // LangGraph (and similar frameworks) accumulate all messages in the output state,
  // so outputs already contain the input messages as a prefix. Detect this overlap
  // and use only the output messages to avoid duplication.
  if (
    messagesFromOutputs.length >= messagesFromInputs.length &&
    messagesFromInputs.every(
      (msg, i) => msg.role === messagesFromOutputs[i].role && msg.content === messagesFromOutputs[i].content,
    )
  ) {
    return messagesFromOutputs;
  }

  return messagesFromInputs.concat(messagesFromOutputs);
};

const getChatToolsFromSpan = (toolsAttributeValue: any, getInputs: () => any): ModelTraceChatTool[] | undefined => {
  // if the `mlflow.chat.tools` attribute is provided
  // and in the correct format, return it as-is
  if (Array.isArray(toolsAttributeValue) && toolsAttributeValue.every(isModelTraceChatTool)) {
    return toolsAttributeValue;
  }

  // otherwise, attempt to parse tools from inputs
  // TODO: support langchain format for tool inputs
  const inputs = getInputs();
  if (Array.isArray(inputs?.tools) && inputs?.tools?.every(isModelTraceChatTool)) {
    return inputs.tools;
  }

  return undefined;
};

const getCostFromSpan = (costAttributeValue: any): SpanCostInfo | undefined => {
  if (
    costAttributeValue &&
    typeof costAttributeValue === 'object' &&
    'input_cost' in costAttributeValue &&
    'output_cost' in costAttributeValue &&
    'total_cost' in costAttributeValue
  ) {
    return costAttributeValue as SpanCostInfo;
  }
  return undefined;
};

export const normalizeNewSpanData = (
  span: ModelTraceSpan,
  rootStartTime: number,
  rootEndTime: number,
  children: ModelTraceSpanNode[],
  assessmentMap: Record<string, Assessment[]>,
  traceId: string,
): ModelTraceSpanNode => {
  const spanType = tryDeserializeAttribute(getSpanAttribute(span.attributes, 'mlflow.spanType') as string);
  const rawInputs = getSpanAttribute(span.attributes, 'mlflow.spanInputs');
  const rawOutputs = getSpanAttribute(span.attributes, 'mlflow.spanOutputs');
  const inputs = once(() => tryDeserializeAttribute(rawInputs as string));
  const outputs = once(() => tryDeserializeAttribute(rawOutputs as string));
  const parentId = getModelTraceSpanParentId(span);
  const spanId = getModelTraceSpanId(span);

  const assessments = assessmentMap[spanId] ?? [];
  if (!parentId) {
    // assessments that are not associated with a specific
    // span should be displayed at the root.
    assessments.push(...(assessmentMap[''] ?? []));
  }

  // data that powers the "chat" tab
  const rawMessages = getSpanAttribute(span.attributes, 'mlflow.chat.messages');
  const rawTools = getSpanAttribute(span.attributes, 'mlflow.chat.tools');
  const messageFormat = tryDeserializeAttribute(getSpanAttribute(span.attributes, 'mlflow.message.format') as string);
  const chatMessages = once(() =>
    getChatMessagesFromSpan(tryDeserializeAttribute(rawMessages as string), inputs, outputs, messageFormat, children),
  );
  const chatTools = once(() => getChatToolsFromSpan(tryDeserializeAttribute(rawTools as string), inputs));

  // Extract model name, cost info, and linked gateway trace ID
  const modelName = tryDeserializeAttribute(getSpanAttribute(span.attributes, SPAN_ATTRIBUTE_MODEL_KEY) as string);
  const cost = getCostFromSpan(
    tryDeserializeAttribute(getSpanAttribute(span.attributes, SPAN_ATTRIBUTE_COST_KEY) as string),
  );
  const linkedGatewayTraceId = tryDeserializeAttribute(
    getSpanAttribute(span.attributes, SPAN_ATTRIBUTE_LINKED_GATEWAY_TRACE_ID_KEY) as string,
  );
  const logLevel = parseSpanLogLevel(getSpanAttribute(span.attributes, SPAN_LOG_LEVEL_ATTRIBUTE_KEY));

  // remove other private mlflow attributes
  const publicAttributes = omitBy(span.attributes, (_, key) => key.startsWith('mlflow.'));
  const attributes = once(() => mapValues(publicAttributes, (value) => tryDeserializeAttribute(value)));
  const events = span.events;
  const links = span.links;
  const start = (Number(getModelTraceSpanStartTime(span)) - rootStartTime) / 1000;
  const end = (Number(getModelTraceSpanEndTime(span) ?? rootEndTime) - rootStartTime) / 1000;

  return {
    title: span.name,
    icon: (
      <ModelTraceExplorerIcon
        type={getIconTypeForSpan(spanType)}
        hasException={getSpanExceptionCount(span) > 0}
        isRootSpan={!parentId}
      />
    ),
    type: spanType,
    key: spanId,
    start,
    end,
    children: children.slice().sort((a, b) => a.start - b.start),
    get inputs() {
      return inputs();
    },
    get outputs() {
      return outputs();
    },
    get attributes() {
      return attributes();
    },
    events,
    links,
    chatMessageFormat: messageFormat,
    get chatMessages() {
      return chatMessages();
    },
    get chatTools() {
      return chatTools();
    },
    parentId,
    assessments,
    traceId,
    modelName,
    cost,
    linkedGatewayTraceId,
    logLevel,
  };
};

const base64ToHex = (base64: string): string => {
  const binaryString = atob(base64);
  const binaryLen = binaryString.length;
  let hex = '';
  for (let i = 0; i < binaryLen; i++) {
    const charCode = binaryString.charCodeAt(i);
    hex += charCode.toString(16).padStart(2, '0');
  }
  return hex;
};

// mlflow span ids are meant to be interpreted as hex strings
export const decodeSpanId = (spanId: string | null | undefined, isV3Span: boolean): string => {
  if (!spanId) {
    return '';
  }

  // v3 span ids are base64 encoded
  // only attempt decoding if the id length is less than 16 chars
  if (isV3Span && spanId.length < 16) {
    try {
      return base64ToHex(spanId);
    } catch (e) {
      // if base64 decoding fails, just return the original spanId
      return spanId;
    }
  }

  // old V2 span ids (pre-March 2025) are in hex with a 0x prefix
  if (spanId.startsWith('0x')) {
    return spanId.slice(2);
  }

  // new V2 span ids have the prefix stripped
  return spanId;
};

// Link trace ids arrive base64-encoded from OTLP endpoints (V3 traces/get,
// V4 batchGet) but as `tr-<hex>` from the artifact route. Normalize to the
// `tr-<hex>` form the links UI and batch trace-info lookup expect.
export const decodeLinkTraceId = (traceId: string | null | undefined): string => {
  if (!traceId) {
    return '';
  }

  // Already in MLflow V3 (`tr-…`) or V4 (`trace:/…`) form.
  if (traceId.startsWith('tr-') || traceId.startsWith('trace:/')) {
    return traceId;
  }

  try {
    return `tr-${base64ToHex(traceId)}`;
  } catch (e) {
    // if base64 decoding fails, just return the original traceId
    return traceId;
  }
};

export function isV3ModelTraceInfo(
  info:
    | Pick<ModelTraceInfoV3, 'trace_location' | 'trace_id'>
    | ModelTrace['info']
    | { trace?: { trace_info?: ModelTrace['info'] } }
    | undefined,
): info is ModelTraceInfoV3 {
  if (!info) {
    return false;
  }

  return 'trace_location' in info;
}

export const getTraceHref = (traceId: string, traceInfo: ModelTrace['info'] | undefined): string | undefined => {
  const experimentId = getTraceInfoExperimentId(traceInfo);
  if (!experimentId) return undefined;
  const params = new URLSearchParams({ traceId });
  return `${getExperimentPageTracesTabRoute(experimentId)}?${params.toString()}`;
};

export const getTraceInfoExperimentId = (traceInfo: ModelTrace['info'] | undefined): string | undefined => {
  if (!traceInfo) return undefined;
  return isV3ModelTraceInfo(traceInfo)
    ? getExperimentIdFromTraceLocation(traceInfo.trace_location)
    : traceInfo.experiment_id;
};

/**
 * A host can list traces from many experiments, so its experiment stands in only for a trace that names none.
 * Empty ids count as unknown.
 */
export const resolveTraceExperimentId = ({
  traceExperimentId,
  hostExperimentId,
  routeExperimentId,
}: {
  traceExperimentId?: string;
  hostExperimentId?: string;
  routeExperimentId?: string;
}): string | undefined => traceExperimentId || hostExperimentId || routeExperimentId || undefined;

export function isV4ModelTraceSpan(span: ModelTraceSpan): span is ModelTraceSpanV4 {
  return 'start_time_unix_nano' in span && Array.isArray(span.attributes);
}

export function isV3ModelTraceSpan(span: ModelTraceSpan): span is ModelTraceSpanV3 {
  return 'start_time_unix_nano' in span;
}

export function isV2ModelTraceSpan(span: ModelTraceSpan): span is ModelTraceSpanV2 {
  return 'parent_id' in span;
}

export function getModelTraceSpanId(span: ModelTraceSpan): string {
  return isV3ModelTraceSpan(span) || isV4ModelTraceSpan(span)
    ? decodeSpanId(span.span_id ?? '', true)
    : decodeSpanId(span.context?.span_id ?? '', false);
}

export function getModelTraceSpanParentId(span: ModelTraceSpan): string {
  return isV3ModelTraceSpan(span) || isV4ModelTraceSpan(span)
    ? decodeSpanId(span.parent_span_id ?? '', true)
    : decodeSpanId(span.parent_id ?? '', false);
}

export function getModelTraceSpanStartTime(span: ModelTraceSpan): number {
  return isV3ModelTraceSpan(span) || isV4ModelTraceSpan(span)
    ? Number(span.start_time_unix_nano)
    : Number(span.start_time);
}

export function getModelTraceSpanEndTime(span: ModelTraceSpan): number {
  return isV3ModelTraceSpan(span) || isV4ModelTraceSpan(span) ? Number(span.end_time_unix_nano) : Number(span.end_time);
}

export function getModelTraceId(trace: ModelTrace): string {
  return isV3ModelTraceInfo(trace.info) ? trace.info.trace_id : (trace.info.request_id ?? '');
}

// get the size of the trace in bytes, or null if the size is not available
export function getModelTraceSize(trace: ModelTrace): number | null {
  if (!isV3ModelTraceInfo(trace.info)) {
    return null;
  }

  const size = Number(trace.info?.trace_metadata?.['mlflow.trace.sizeBytes']);
  return !isNil(size) && !isNaN(size) ? size : null;
}

/**
 * Parses a model trace into a single tree starting with the root span.
 * @param trace - The model trace to parse.
 * @returns The tree starting with the root span.
 */
export function parseModelTraceToTree(trace: ModelTrace): ModelTraceSpanNode | null {
  const topLevelSpans = parseModelTraceToTreeWithMultipleRoots(trace);
  if (!topLevelSpans || topLevelSpans.length !== 1) {
    return null;
  }
  return topLevelSpans[0];
}

/**
 * Parses a model trace into a tree of ModelTraceSpanNodes.
 * @param trace - The model trace to parse.
 * @returns The top-level nodes in the trace. This is a single root span when the trace is complete,
 * but can be multiple spans when the trace is in-progress and root span is not yet emitted.
 */
export function parseModelTraceToTreeWithMultipleRoots(trace: ModelTrace): ModelTraceSpanNode[] {
  const traceId = getModelTraceId(trace);
  const rawSpans = trace.trace_data?.spans ?? trace.data.spans;

  // Normalize span attributes to the common format (K/V list to map).
  const spans = rawSpans.map(convertOtelAttributesToMap);
  const spanMap: { [span_id: string]: ModelTraceSpan } = {};
  const relationMap: { [span_id: string]: string[] } = {};

  if (!spans || spans.length === 0) {
    return [];
  }

  spans.forEach((span) => {
    const spanId = getModelTraceSpanId(span);
    spanMap[spanId] = span;
    relationMap[spanId] = [];
  });

  // Populate child relationships only when the parent exists in the partial set
  spans.forEach((span) => {
    const spanId = getModelTraceSpanId(span);
    const parentId = getModelTraceSpanParentId(span);
    relationMap[parentId]?.push(spanId);
  });

  // Compute a global time window for the tree
  let globalStartTime = Infinity;
  let globalEndTime = -Infinity;
  for (const span of spans) {
    globalStartTime = Math.min(globalStartTime, getModelTraceSpanStartTime(span));
    globalEndTime = Math.max(globalEndTime, getModelTraceSpanEndTime(span));
  }
  const assessmentMap = getAssessmentMap(trace.info);

  function getSpanNodeFromData(span_id: string): ModelTraceSpanNode {
    const span = spanMap[span_id];
    const children = relationMap[span_id].map(getSpanNodeFromData);

    // not using `isV2Span` here because for legacy reasons,
    // V1 and V2 are rolled into in the same type. "parent_id" is
    // the way we distinguish between the two.
    if (isV3ModelTraceSpan(span) || isV4ModelTraceSpan(span) || 'parent_id' in span) {
      // reusing the same function for v2 and v3 as the changes are small
      return normalizeNewSpanData(span, globalStartTime, globalEndTime, children, assessmentMap, traceId);
    }

    // v1 spans
    const spanType = span.span_type ?? ModelSpanType.UNKNOWN;
    const logLevel = parseSpanLogLevel(getSpanAttribute(span.attributes, SPAN_LOG_LEVEL_ATTRIBUTE_KEY));
    return {
      title: span.name,
      icon: <ModelTraceExplorerIcon type={getIconTypeForSpan(spanType)} />,
      type: spanType as ModelSpanType,
      key: span.context.span_id,
      start: Number(span.start_time) - globalStartTime,
      // default to the end of the root span if the span has no end time.
      // this can happen if an exception was thrown in the span.
      end: Number(span.end_time ?? globalEndTime) - globalStartTime,
      children: children.slice().sort((a, b) => a.start - b.start),
      inputs: span.inputs,
      outputs: span.outputs,
      attributes: span.attributes,
      events: span.events,
      parentId: span.parent_id ?? span.parent_span_id,
      assessments: [],
      traceId,
      logLevel,
    };
  }

  // While the trace is in-progress, there can be multiple top-level spans.
  const topLevelNodes = new Array<ModelTraceSpanNode>();
  spans.forEach((s) => {
    const parentId = getModelTraceSpanParentId(s);
    if (!parentId || !spanMap[parentId]) {
      topLevelNodes.push(getSpanNodeFromData(getModelTraceSpanId(s)));
    }
  });
  return topLevelNodes;
}

export const getModelTraceTimelineRange = (
  topLevelNodes: Pick<ModelTraceSpanNode, 'key' | 'start' | 'end'>[] | undefined,
  comparisonNodeMap: Record<string, Pick<ModelTraceSpanNode, 'key' | 'start' | 'end'>> = {},
): { traceStartTime: number; traceEndTime: number } => {
  if (!topLevelNodes || topLevelNodes.length === 0) {
    return { traceStartTime: 0, traceEndTime: 0 };
  }
  // A comparison's merged spans keep baseline times, so include their candidate sides: a longer
  // candidate's later spans would otherwise fall outside the timeline.
  let traceStartTime = Infinity;
  let traceEndTime = -Infinity;
  for (const node of topLevelNodes) {
    const candidateNode = comparisonNodeMap[String(node.key)];
    traceStartTime = Math.min(traceStartTime, node.start, candidateNode ? candidateNode.start : Infinity);
    traceEndTime = Math.max(traceEndTime, node.end, candidateNode ? candidateNode.end : -Infinity);
  }
  return { traceStartTime, traceEndTime };
};

// returns a map of { [span_id: string] : Assessment[] }
export const getAssessmentMap = (traceInfo: ModelTrace['info']): Record<string, Assessment[]> => {
  let assessments: Assessment[] = [];
  if (isV3ModelTraceInfo(traceInfo)) {
    assessments = traceInfo.assessments ?? [];
  } else {
    assessments = getAssessmentsFromTags(traceInfo.tags);
  }

  // hydrate the assessments with the overridden assessment objects
  const assessmentsById = keyBy(assessments, 'assessment_id');
  Object.values(assessmentsById).forEach((assessment) => {
    if (assessment.overrides) {
      const overriddenAssessment = assessmentsById[assessment.overrides];
      assessment.overriddenAssessment = overriddenAssessment;
    }
  });

  assessments = Object.values(assessmentsById);

  // construct the map by reducing over the assessments
  const assessmentMap = assessments.reduce((acc: Record<string, Assessment[]>, assessment: Assessment) => {
    const spanId = assessment.span_id ?? '';
    if (!acc[spanId]) {
      acc[spanId] = [];
    }
    acc[spanId].push(assessment);
    return acc;
  }, {});

  // sort the assessments by last_update_time
  Object.keys(assessmentMap).forEach((spanId) => {
    assessmentMap[spanId].sort(
      (a, b) => new Date(b.last_update_time).getTime() - new Date(a.last_update_time).getTime(),
    );
  });

  return assessmentMap;
};

// parses assessments out from the trace tags
const getAssessmentsFromTags = (tags: ModelTrace['info']['tags']): Assessment[] => {
  if (!tags) {
    return [];
  }

  const tagList = Array.isArray(tags) ? tags : Object.entries(tags).map(([key, value]) => ({ key, value }));

  return tagList.filter(({ key }) => key.startsWith('mlflow.assessment.')).map(({ value }) => JSON.parse(value));
};

// this function attempts to extract the trace version from
// a given source (either request_metadata or tags)
export function findTraceVersionByKey(
  source: { [key: string]: string } | { key: string; value: string }[] | undefined,
): string | undefined {
  if (!source) {
    return undefined;
  }

  if (isArray(source)) {
    return source.find((tag) => tag.key === MLFLOW_TRACE_SCHEMA_VERSION_KEY)?.value;
  }

  return source[MLFLOW_TRACE_SCHEMA_VERSION_KEY];
}

// this function determines whether an object is a ModelTrace by asserting
// that the object has the `data` and `info` fields, and that the
// trace info contains the `mlflow.trace_schema.version` key
export const isModelTrace = (trace: any): trace is ModelTrace => {
  const traceInfo = trace?.info;
  const traceData = trace?.data;
  if (!traceInfo || !traceData || !traceData?.spans) {
    return false;
  }

  // request_metadata is for V2 traces, trace_metadata is for V3 traces
  const metadata = traceInfo?.request_metadata ?? traceInfo?.trace_metadata;
  if (metadata && findTraceVersionByKey(metadata)) {
    return true;
  }

  const tags = traceInfo?.tags;
  if (tags && findTraceVersionByKey(tags)) {
    return true;
  }

  return false;
};

export const createListFromObject = (
  obj: { [key: string]: any } | string[] | string | boolean | number | undefined,
) => {
  if (isNil(obj)) {
    return [];
  }

  if (Array.isArray(obj) || isString(obj) || isNumber(obj) || isBoolean(obj)) {
    return [{ key: '', value: JSON.stringify(obj, null, 2) }];
  }

  return Object.entries(obj).map(([key, value]) => {
    return { key, value: JSON.stringify(value, null, 2) };
  });
};

/**
 * Builds a single JSON string from a key-value list
 * Used for aggregated table view. Duplicate keys overwrite; parse errors fall back to raw string.
 */
export const buildAggregatedJsonFromKeyValueList = (list: { key: string; value: string }[]): string => {
  if (!Array.isArray(list)) {
    return '{}';
  }
  const obj: Record<string, unknown> = {};
  for (const { key, value } of list) {
    try {
      obj[key] = JSON.parse(value);
    } catch {
      obj[key] = value;
    }
  }
  return JSON.stringify(obj, null, 2);
};

export const getHighlightedSpanComponents = ({
  searchFilter,
  data,
  activeMatchBackgroundColor,
  inactiveMatchBackgroundColor,
  containsActiveMatch,
  activeMatch,
  scrollToActiveMatch,
}: {
  searchFilter: string;
  data: string;
  activeMatchBackgroundColor: string;
  inactiveMatchBackgroundColor: string;
  containsActiveMatch: boolean;
  activeMatch: SearchMatch;
  scrollToActiveMatch: (node: HTMLSpanElement) => void;
}) => {
  // splitting by regex retains the matches in the array,
  // which makes it easier to handle stuff like preserving
  // the original case of the match.
  const regex = new RegExp(`(${escapeRegExp(searchFilter.trim())})`, 'gi');
  const parts = data.split(regex);
  const spans: React.ReactNode[] = [];
  let matchIndex = 0;

  for (let i = 0; i < parts.length; i++) {
    if (parts[i].toLowerCase().includes(searchFilter.toLowerCase().trim())) {
      const isActiveMatch = containsActiveMatch && activeMatch.matchIndex === matchIndex;
      const backgroundColor = isActiveMatch ? activeMatchBackgroundColor : inactiveMatchBackgroundColor;
      const span = (
        <span ref={isActiveMatch ? scrollToActiveMatch : null} key={i} css={{ backgroundColor, scrollMarginTop: 50 }}>
          {parts[i]}
        </span>
      );
      matchIndex++;
      spans.push(span);
    } else {
      spans.push(parts[i]);
    }
  }

  return spans;
};

export const isRetrieverDocument = (document: any): document is RetrieverDocument => {
  return has(document, 'page_content');
};

export const isRenderableRetrieverSpan = (span: ModelTraceSpanNode): boolean => {
  return (
    span.type === ModelSpanType.RETRIEVER &&
    Array.isArray(span.outputs) &&
    span.outputs.length > 0 &&
    every(span.outputs, isRetrieverDocument)
  );
};

export const getEventAttributeKey = (name: string, index: number, attribute: string): string => {
  return `${name}-${index}-${attribute}`;
};

export const getSpanExceptionEvents = (span: ModelTraceSpanNode | ModelTraceSpan): ModelTraceEvent[] => {
  return (span.events ?? []).filter((event) => event.name === 'exception');
};

export const getSpanExceptionCount = (span: ModelTraceSpanNode | ModelTraceSpan): number => {
  return getSpanExceptionEvents(span).length;
};

export const isModelTraceChatToolParamProperty = (obj: any): obj is ModelTraceChatToolParamProperty => {
  if (isNil(obj)) {
    return false;
  }

  if (!isNil(obj.type) && !isString(obj.type)) {
    return false;
  }

  if (!isNil(obj.description) && !isString(obj.description)) {
    return false;
  }

  if (!isNil(obj.enum) && !Array.isArray(obj.enum)) {
    return false;
  }

  return true;
};

export const isModelTraceChatTool = (obj: any): obj is ModelTraceChatTool => {
  if (isNil(obj) || obj.type !== 'function' || !has(obj, 'function.name')) {
    return false;
  }

  // conditional validation for the `parameters` field
  const parameters = obj.function?.parameters;
  if (!isNil(parameters)) {
    // if `required` is present, it must be a list of strings
    const required = parameters.required;
    if (!isNil(required) && (!Array.isArray(required) || !required.every(isString))) {
      return false;
    }

    const properties = parameters.properties;
    if (!isNil(properties) && !Object.values(properties).every(isModelTraceChatToolParamProperty)) {
      return false;
    }
  }

  return true;
};

export const isModelTraceToolCall = (obj: any): obj is ModelTraceToolCall => {
  return obj && isString(obj.id) && isString(obj.function?.arguments) && isString(obj.function?.name);
};

const isContentPart = (part: any) => {
  switch (part.type) {
    case 'text':
    case 'input_text':
    case 'output_text':
      return isString(part.text);
    case 'image_url':
      const { image_url } = part;
      if (isNil(image_url)) {
        return false;
      }
      return isString(image_url.url) && (isNil(image_url.detail) || ['auto', 'low', 'high'].includes(image_url.detail));
    case 'input_audio':
      const { input_audio } = part;
      if (isNil(input_audio)) {
        return false;
      }
      return isString(input_audio.data) && (isNil(input_audio.format) || ['wav', 'mp3'].includes(input_audio.format));
    case 'image':
      // Anthropic format: {"type": "image", "source": {"type": "base64", "data": "..."}}
      return !isNil(part.source) && isString((part as any).source.data);
    default:
      return false;
  }
};

const isContentType = (content: any) => {
  if (isNil(content) || isString(content)) {
    return true;
  }

  if (isArray(content)) {
    return content.every((part) => isContentPart(part));
  }

  return false;
};

export const isModelTraceChatMessage = (message: any): message is ModelTraceChatMessage => {
  if (!isRawModelTraceChatMessage(message)) {
    return false;
  }

  return isNil(message.content) || isString(message.content);
};

export const isRawModelTraceChatMessage = (message: any): message is RawModelTraceChatMessage => {
  if (!message) {
    return false;
  }

  if (message.tool_calls) {
    if (!Array.isArray(message.tool_calls)) {
      return false;
    }

    if (!message.tool_calls.every(isModelTraceToolCall)) {
      return false;
    }
  }

  if (message.parts && isNil(message.content)) {
    // This is OpenTelemetry GenAI semantic conventions. We parse it separately.
    // https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-input-messages.json
    return false;
  }

  if (message.type === 'reasoning') {
    return true;
  }

  // verify if the message content is a valid content type or not
  if (!isContentType(message.content)) {
    return false;
  }

  return (
    message.role === 'user' || message.role === 'assistant' || message.role === 'system' || message.role === 'tool'
  );
};

export const isModelTraceChatInput = (obj: any): obj is ModelTraceChatInput => {
  return (
    obj && Array.isArray(obj.messages) && obj.messages.length > 0 && obj.messages.every(isRawModelTraceChatMessage)
  );
};

export const isModelTraceChoices = (obj: any): obj is ModelTraceChatResponse['choices'] => {
  return (
    Array.isArray(obj) &&
    obj.length > 0 &&
    obj.every((choice: any) => has(choice, 'message') && isRawModelTraceChatMessage(choice.message))
  );
};

export const isModelTraceChatResponse = (obj: any): obj is ModelTraceChatResponse => {
  return obj && isModelTraceChoices(obj.choices);
};

/**
 * Attempt to normalize a conversation, return null in case the format is unrecognized.
 * Defaults to checking OpenAI format if not provided, as it is a common case.
 *
 * Supported formats:
 *   1. Langchain chat inputs
 *   2. Langchain chat results
 *   3. OpenAI ChatCompletions inputs
 *   4. OpenAI ChatCompletions responses
 *   5. OpenAI Responses inputs
 *   6. OpenAI Responses output
 *   7. LlamaIndex chat responses
 *   8. DSPy chat inputs
 *   8. DSPy chat outputs
 *   9. Gemini inputs
 *  10. Gemini outputs
 *  11. Anthropic inputs
 *  12. Anthropic outputs
 *  13. OpenAI Agent inputs
 *  14. OpenAI Agent outputs
 *  15. Autogen inputs
 *  16. Autogen outputs
 *  17. Bedrock inputs
 *  18. Bedrock outputs
 *  19. Vercel AI inputs
 *  20. Vercel AI outputs
 *  21. PydanticAI inputs
 *  22. PydanticAI outputs
 */
const normalizeOpenAIFormats = (input: any): ModelTraceChatMessage[] | null =>
  normalizeOpenAIChatInput(input) ??
  normalizeOpenAIChatResponse(input) ??
  normalizeOpenAIResponsesOutput(input) ??
  normalizeOpenAIResponsesStreamingOutput(input);

export const normalizeConversation = (input: any, messageFormat?: string): ModelTraceChatMessage[] | null => {
  // wrap in try/catch to avoid crashing the UI. we're doing a lot of type coercion
  // and formatting, and it's possible that we miss some edge cases. in case of an error,
  // simply return null to signify that the input is not a chat input.
  try {
    // if the input is already in the correct format, return it
    if (Array.isArray(input) && input.length > 0 && input.every(isRawModelTraceChatMessage)) {
      return compact(input.map(prettyPrintChatMessage));
    }

    switch (messageFormat) {
      case 'langchain': {
        const langchainMessages =
          normalizeLangchainChatInput(input) ??
          normalizeLangchainChatResult(input) ??
          // LangChain autolog may serialize messages in OpenAI format
          normalizeOpenAIFormats(input) ??
          normalizeOpenAIResponsesInput(input);
        if (langchainMessages) return langchainMessages;
        break;
      }
      case 'llamaindex':
        const llamaIndexMessages = normalizeLlamaIndexChatInput(input) ?? normalizeLlamaIndexChatResponse(input);
        if (llamaIndexMessages) return llamaIndexMessages;
        break;
      case 'openai':
        const openAIMessages = normalizeOpenAIFormats(input) ?? normalizeOpenAIResponsesInput(input);
        if (openAIMessages) return openAIMessages;
        break;
      case 'dspy':
        const dspyMessages = normalizeDspyChatInput(input) ?? normalizeDspyChatOutput(input);
        if (dspyMessages) return dspyMessages;
        break;
      case 'gemini':
        const geminiMessages = normalizeGeminiChatInput(input) ?? normalizeGeminiChatOutput(input);
        if (geminiMessages) return geminiMessages;
        break;
      case 'anthropic':
        const anthropicMessages = normalizeAnthropicChatInput(input) ?? normalizeAnthropicChatOutput(input);
        if (anthropicMessages) return anthropicMessages;
        break;
      case 'mistral':
        const mistralMessages = normalizeMistralChatInput(input) ?? normalizeMistralChatOutput(input);
        if (mistralMessages) return mistralMessages;
        break;
      case 'openai-agent':
        const openAIAgentMessages = normalizeOpenAIAgentInput(input) ?? normalizeOpenAIAgentOutput(input);
        if (openAIAgentMessages) return openAIAgentMessages;
        break;
      case 'autogen':
        const autogenMessages = normalizeAutogenChatInput(input) ?? normalizeAutogenChatOutput(input);
        if (autogenMessages) return autogenMessages;
        break;
      case 'bedrock':
        const bedrockMessages = normalizeBedrockChatInput(input) ?? normalizeBedrockChatOutput(input);
        if (bedrockMessages) return bedrockMessages;
        break;
      case 'vercel_ai':
        const vercelAIMessages = normalizeVercelAIChatInput(input) ?? normalizeVercelAIChatOutput(input);
        if (vercelAIMessages) return vercelAIMessages;
        break;
      case 'pydantic_ai':
        const pydanticAIMessages = normalizePydanticAIChatInput(input) ?? normalizePydanticAIChatOutput(input);
        if (pydanticAIMessages) return pydanticAIMessages;
        break;
      case 'voltagent':
        const voltAgentMessages = normalizeVoltAgentChatInput(input) ?? normalizeVoltAgentChatOutput(input);
        if (voltAgentMessages) return voltAgentMessages;
        break;
      default:
        const chatMessages =
          normalizeOpenAIFormats(input) ?? normalizeLangchainChatInput(input) ?? normalizeLangchainChatResult(input);
        if (chatMessages) return chatMessages;
        const geminiFallbackMessages = normalizeGeminiChatInput(input) ?? normalizeGeminiChatOutput(input);
        if (geminiFallbackMessages) return geminiFallbackMessages;
        break;
    }

    if (Array.isArray(input) && input.length > 0 && input.every(isOtelGenAIChatMessage)) {
      return compact(input.map(normalizeOtelGenAIChatMessage));
    }

    return null;
  } catch (e) {
    return null;
  }
};

export const prettyPrintToolCall = (toolCall: ModelTraceToolCall): ModelTraceToolCall => {
  // add some spacing to the arguments for better readability
  let args = toolCall.function?.arguments;
  try {
    args = JSON.stringify(JSON.parse(args), null, 2);
  } catch (e) {
    // use original args
  }
  return {
    id: toolCall.id,
    function: {
      arguments: args,
      name: toolCall.function.name,
    },
  };
};

const formatChatContent = (content?: ModelTraceContentType | null): string | undefined | null => {
  if (isNil(content) || isString(content)) {
    return content;
  }

  const contentParts = content
    // eslint-disable-next-line array-callback-return
    .map((part) => {
      switch (part.type) {
        case 'text':
        case 'input_text':
        case 'output_text':
          return part.text;
        case 'image_url':
          const url = part?.image_url?.url;
          return url ? `![](${url})` : '[image]';
        case 'image': {
          // Anthropic format: {"type": "image", "source": {"type": "base64", "media_type": "...", "data": "..."}}
          const source = (part as any)?.source;
          const imageData = source?.data;
          if (!imageData) return '[image]';
          if (isString(imageData) && imageData.startsWith('mlflow-attachment://')) {
            return `![](${imageData})`;
          }
          const mediaType = source?.media_type;
          return mediaType ? `![](data:${mediaType};base64,${imageData})` : '[image]';
        }
        case 'input_audio':
          // Audio parts are rendered as <audio> elements by the component,
          // so they are excluded from the markdown string
          return undefined;
      }
    })
    .filter((part) => part !== undefined);

  // Join with double line breaks for better visual separation
  return contentParts.join('\n\n');
};

const extractAudioParts = (content?: ModelTraceContentType | null): ModelTraceInputAudio[] => {
  if (isNil(content) || isString(content)) {
    return [];
  }
  return content
    .filter(
      (part): part is { type: 'input_audio'; input_audio: ModelTraceInputAudio } =>
        part.type === 'input_audio' &&
        isObject((part as any).input_audio) &&
        isString(((part as any).input_audio as any).data) &&
        isString(((part as any).input_audio as any).format),
    )
    .map((part) => part.input_audio);
};

export const prettyPrintChatMessage = (message: RawModelTraceChatMessage): ModelTraceChatMessage | null => {
  // TODO: support rich rendering of reasoning messages
  // for now, just return null and compact it away in the caller
  // this is because we want to still render the rest of the message
  // outputs.
  if (message.type === 'reasoning') {
    return null;
  }

  const audioParts = extractAudioParts(message.content);

  // Extract audio from assistant message output (e.g., gpt-4o-audio-preview response)
  const messageAudio = (message as any).audio;
  if (messageAudio && isString(messageAudio.data)) {
    const format =
      isString(messageAudio.format) && ['wav', 'mp3'].includes(messageAudio.format) ? messageAudio.format : 'wav';
    audioParts.push({ data: messageAudio.data, format });
  }

  return {
    ...message,
    content: formatChatContent(message.content),
    tool_calls: message.tool_calls?.map(prettyPrintToolCall),
    ...(audioParts.length > 0 ? { audioParts } : {}),
  };
};

export const getDefaultActiveTab = (
  selectedNode: ModelTraceSpanNode | undefined,
): 'chat' | 'content' | 'attributes' | 'events' => {
  if (isNil(selectedNode)) {
    return 'content';
  }

  // Auto-navigate to events tab when span has errors
  if (getSpanExceptionCount(selectedNode) > 0) {
    return 'events';
  }

  if (selectedNode.chatMessages) {
    return 'chat';
  }

  const hasInputsOrOutputs = !isNil(selectedNode.inputs) || !isNil(selectedNode.outputs);
  if (hasInputsOrOutputs) {
    return 'content';
  }

  return 'attributes';
};

/**
 * Processes entire model trace and converts any attributes that are in OTEL key-value array format
 * to a map format.
 */
export const convertOtelAttributesToMap = (modelTraceSpan: ModelTraceSpan): ModelTraceSpan => {
  const getValue = (value: any) => {
    // OTLP AnyValues (e.g. kvlist_value for dict-valued attributes like
    // mlflow.spanInputs) need to be decoded recursively into plain JS values
    return isOtelAnyValue(value) ? decodeOtelAnyValue(value) : value;
  };

  const convertAttributes = (attributes: any) => {
    if (!Array.isArray(attributes)) {
      return attributes;
    }
    return Object.fromEntries(
      attributes.filter((attr) => attr.key && attr.value).map((attr) => [attr.key, getValue(attr.value)]),
    );
  };

  // Links from OTLP endpoints carry base64-encoded ids and K/V-list attributes,
  // so normalize them the same way as span ids and attributes above.
  const convertLink = (link: ModelTraceSpanLink): ModelTraceSpanLink => ({
    ...link,
    trace_id: decodeLinkTraceId(link.trace_id),
    span_id: decodeSpanId(link.span_id, true),
    ...(link.attributes && { attributes: convertAttributes(link.attributes) }),
  });

  return {
    ...modelTraceSpan,
    ...(modelTraceSpan.attributes && { attributes: convertAttributes(modelTraceSpan.attributes) }),
    ...(modelTraceSpan.events && {
      events: modelTraceSpan.events?.map((event) => ({
        ...event,
        attributes: convertAttributes(event.attributes),
      })),
    }),
    ...(modelTraceSpan.links && { links: modelTraceSpan.links.map(convertLink) }),
  };
};

export const useIntermediateNodes = (rootNode: ModelTraceSpanNode | null) => {
  const intermediateNodes = useMemo(() => {
    if (!rootNode) {
      return [];
    }

    // Filter to show important nodes as a flat list
    const nodes = getTimelineTreeNodesList([rootNode]);
    const intermediateNodes = nodes.filter(isNodeImportant);

    return intermediateNodes;
  }, [rootNode]);

  return intermediateNodes;
};

export { doesTraceSupportV4API } from '../genai-traces-table/utils/TraceLocationUtils';

export const createTraceV4SerializedLocation = (location: ModelTraceLocation) => {
  if (location.type === 'MLFLOW_EXPERIMENT') {
    return location.mlflow_experiment?.experiment_id;
  }
  if (location.type === 'INFERENCE_TABLE') {
    return location.inference_table?.full_table_name;
  }
  if (location.type === 'UC_SCHEMA') {
    return `${location.uc_schema?.catalog_name}.${location.uc_schema?.schema_name}`;
  }
  if (location.type === 'UC_TABLE_PREFIX') {
    return `${location.uc_table_prefix?.catalog_name}.${location.uc_table_prefix?.schema_name}.${location.uc_table_prefix?.table_prefix}`;
  }
  return undefined;
};

export const parseTraceV4SerializedLocation = (locationString: string): ModelTraceLocation => {
  const parts = locationString.split('.');
  if (parts.length >= 3 && parts[0] && parts[1] && parts[2]) {
    return {
      type: 'UC_TABLE_PREFIX',
      uc_table_prefix: { catalog_name: parts[0], schema_name: parts[1], table_prefix: parts[2] },
    };
  }
  if (parts.length >= 2 && parts[0] && parts[1]) {
    return { type: 'UC_SCHEMA', uc_schema: { catalog_name: parts[0], schema_name: parts[1] } };
  }
  return { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: locationString } };
};

export const createTraceV4LongIdentifier = (modelTraceInfo: ModelTraceInfoV3) => {
  if (!modelTraceInfo.trace_location) {
    return modelTraceInfo.trace_id;
  }
  const serializedLocation = createTraceV4SerializedLocation(modelTraceInfo.trace_location);
  if (!serializedLocation) {
    return modelTraceInfo.trace_id;
  }

  return `trace:/${serializedLocation}/${modelTraceInfo.trace_id}`;
};

type TraceIdWithLocation = {
  trace_id: string;
  trace_location: string;
};

export const parseV4TraceId = (traceId: string): TraceIdWithLocation | undefined => {
  if (!isV4TraceId(traceId)) {
    return undefined;
  }
  const [, trace_location, trace_id] = traceId.split('/');

  // TODO: Support other trace locations
  return {
    trace_id,
    trace_location,
  };
};

/**
 * Parses a V4 trace ID back into a stub of model trace info with trace ID and location
 */
export const parseV4TraceIdToObject = (traceId: string): Partial<ModelTraceInfoV3> | undefined => {
  const parsedTraceId = parseV4TraceId(traceId);
  if (!parsedTraceId) {
    return undefined;
  }
  return {
    trace_id: parsedTraceId.trace_id,
    trace_location: parseTraceV4SerializedLocation(parsedTraceId.trace_location),
  };
};

export const isV4TraceId = (traceId: string): boolean => {
  return traceId.startsWith('trace:/');
};

export const getTotalTokens = (traceInfo: ModelTraceInfoV3): number | null => {
  const tokenUsage = traceInfo.trace_metadata?.[TOKEN_USAGE_METADATA_KEY];
  if (!tokenUsage) {
    return null;
  }

  try {
    const parsedTokenUsage = JSON.parse(tokenUsage);
    return parsedTokenUsage?.total_tokens ?? null;
  } catch {
    return null;
  }
};

export const getTraceTokenUsage = (
  traceInfo: ModelTraceInfoV3,
): {
  input_tokens?: number;
  output_tokens?: number;
  total_tokens?: number;
  cache_read_input_tokens?: number;
  cache_creation_input_tokens?: number;
} => parseJSONSafe(traceInfo?.trace_metadata?.[TOKEN_USAGE_METADATA_KEY] ?? '{}');

export const getTraceCost = (
  traceInfo: ModelTraceInfoV3,
): { input_cost?: number; output_cost?: number; total_cost?: number } =>
  parseJSONSafe(traceInfo?.trace_metadata?.[COST_METADATA_KEY] ?? '{}');

export const isSessionLevelAssessment = (assessment: Assessment): boolean => {
  return !isEmpty(assessment.metadata?.[ASSESSMENT_SESSION_METADATA_KEY]);
};

/**
 * Filters the provided assessments to only include those that are at the trace level
 * (i.e., not associated with a specific session) or are IssueReferenceAssessment types.
 */
export const getTraceLevelAssessments = (assessments?: Assessment[]) =>
  assessments?.filter((assessment) => !isSessionLevelAssessment(assessment) || 'issue' in assessment) ?? [];

export const isValidException = (
  event: ModelTraceEvent,
): event is ModelTraceEvent & {
  attributes: {
    'exception.type': string;
    'exception.message': string;
    'exception.stacktrace'?: string;
    'exception.escaped'?: boolean;
  };
} => {
  const stackTraceExists = event?.attributes && 'exception.stacktrace' in event.attributes;
  const stackTraceIsString = typeof event.attributes?.['exception.stacktrace'] === 'string';

  return Boolean(
    event?.attributes &&
    typeof event.attributes['exception.type'] === 'string' &&
    typeof event.attributes['exception.message'] === 'string' &&
    (stackTraceExists ? stackTraceIsString : true),
  );
};

const CHUNK_RELEVANCE_ASSESSMENT_NAMES = ['chunk_relevance', 'retrieval_relevance'];

export const isChunkRelevanceAssessment = (assessment: Assessment): boolean =>
  CHUNK_RELEVANCE_ASSESSMENT_NAMES.includes(assessment.assessment_name);

export const getAssessmentDocumentIndex = (assessment: Assessment): number | undefined => {
  const spanOutputKey = assessment.metadata?.[MLFLOW_SPAN_OUTPUT_KEY] ?? assessment.metadata?.[CHUNK_INDEX_KEY];
  if (isNil(spanOutputKey)) return undefined;
  const index = Number(spanOutputKey);
  return Number.isNaN(index) ? undefined : index;
};

export const buildDocumentRelevanceAssessmentMap = (assessments: Assessment[]): Map<number, Assessment> => {
  const map = new Map<number, Assessment>();
  for (const assessment of assessments) {
    if (!isChunkRelevanceAssessment(assessment)) continue;
    const index = getAssessmentDocumentIndex(assessment);
    if (index !== undefined) map.set(index, assessment);
  }
  return map;
};
