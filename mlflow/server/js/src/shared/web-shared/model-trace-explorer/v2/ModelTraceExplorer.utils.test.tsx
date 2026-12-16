import { describe, expect, it } from '@jest/globals';

import type {
  Assessment,
  ModelTraceChatMessage,
  ModelTraceSpanNode,
  RawModelTraceChatMessage,
} from './ModelTrace.types';
import { ModelSpanType, type ModelTraceSpanV3 } from './ModelTrace.types';
import {
  MOCK_CHAT_SPAN,
  MOCK_CHAT_TOOL_CALL_SPAN,
  MOCK_OPENAI_CHAT_INPUT,
  MOCK_OPENAI_CHAT_OUTPUT,
  MOCK_OTEL_TRACE,
  MOCK_OVERRIDDING_ASSESSMENT,
  MOCK_ROOT_ASSESSMENT,
  MOCK_SPAN_ASSESSMENT,
  MOCK_TRACE,
  MOCK_TRACE_INFO_V2,
  MOCK_TRACE_INFO_V3,
  MOCK_V3_SPANS,
  MOCK_V3_TRACE,
} from '../ModelTraceExplorer.test-utils';
import {
  parseModelTraceToTree,
  parseModelTraceToTreeWithMultipleRoots,
  searchTree,
  getMatchesFromSpan,
  normalizeConversation,
  isModelTraceChatTool,
  normalizeNewSpanData,
  prettyPrintChatMessage,
  isRawModelTraceChatMessage,
  isModelTrace,
  isModelTraceChatMessage,
  getAssessmentMap,
  decodeSpanId,
  getDefaultActiveTab,
  getTotalTokens,
  getTraceCost,
  convertOtelAttributesToMap,
  isSessionLevelAssessment,
  createTraceV4SerializedLocation,
  parseTraceV4SerializedLocation,
  getRootSpanTimeToFirstTokenMs,
  tryDeserializeAttribute,
  buildModelTraceComparisonForest,
  getModelTraceTimelineRange,
  pairModelTraceSpanTrees,
} from './ModelTraceExplorer.utils';
import { SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY } from '../constants';
import { TEST_SPAN_FILTER_STATE } from './timeline-tree/TimelineTree.test-utils';

const createComparisonNode = (key: string, title: string, children: ModelTraceSpanNode[] = []): ModelTraceSpanNode => ({
  key,
  title,
  children,
  attributes: {},
  start: 0,
  end: 1,
  type: ModelSpanType.CHAIN,
  assessments: [],
  traceId: 'test',
});

describe('buildModelTraceComparisonForest', () => {
  it('keeps baseline order and appends candidate-only spans to the combined tree', () => {
    const baselineShared = createComparisonNode('baseline-shared', 'shared');
    const candidateShared = createComparisonNode('candidate-shared', 'shared');
    const baselineRoot = createComparisonNode('baseline-root', 'root', [
      baselineShared,
      createComparisonNode('baseline-only', 'removed'),
    ]);
    const candidateRoot = createComparisonNode('candidate-root', 'root', [
      candidateShared,
      createComparisonNode('candidate-only', 'added'),
    ]);

    const result = buildModelTraceComparisonForest([baselineRoot], [candidateRoot]);

    expect(result.topLevelNodes).toHaveLength(1);
    expect(result.topLevelNodes[0].children?.map((node) => node.title)).toEqual(['shared', 'removed', 'added']);
    expect(result.comparisonNodeMap['baseline-root']).toBe(candidateRoot);
    expect(result.comparisonNodeMap['baseline-shared']).toBe(candidateShared);
    expect(result.comparisonNodeRoleMap['baseline-only']).toBe('baseline');
    expect(result.comparisonNodeRoleMap['candidate-only']).toBe('candidate');
  });

  it('remaps one-sided children to their displayed parent IDs', () => {
    const baselineRoot = createComparisonNode('baseline-root', 'root');
    const candidateOnlyChild = createComparisonNode('candidate-child', 'candidate-only');
    const candidateOnlyGrandchild = createComparisonNode('candidate-grandchild', 'candidate-grandchild');
    candidateOnlyChild.children = [candidateOnlyGrandchild];
    const candidateRoot = createComparisonNode('candidate-root', 'root', [candidateOnlyChild]);

    const result = buildModelTraceComparisonForest([baselineRoot], [candidateRoot]);
    const displayedChild = result.topLevelNodes[0].children?.[0];

    expect(displayedChild?.parentId).toBe('baseline-root');
    expect(displayedChild?.children?.[0].parentId).toBe('candidate-child');
    expect(result.topLevelNodes[0].parentId).toBeUndefined();
  });

  it.each([
    {
      description: 'candidate insertion between matching inputs',
      baselineInputs: ['alpha', 'beta'],
      candidateInputs: ['alpha', 'gamma', 'beta'],
      expectedRows: ['alpha↔alpha', '—↔gamma', 'beta↔beta'],
      expectedPairs: ['alpha↔alpha', 'beta↔beta'],
    },
    {
      description: 'candidate removal between matching inputs',
      baselineInputs: ['alpha', 'gamma', 'beta'],
      candidateInputs: ['alpha', 'beta'],
      expectedRows: ['alpha↔alpha', 'gamma↔—', 'beta↔beta'],
      expectedPairs: ['alpha↔alpha', 'beta↔beta'],
    },
    {
      description: 'changed inputs before a later matching input',
      baselineInputs: ['gamma', 'beta'],
      candidateInputs: ['alpha-timeout', 'alpha-success', 'beta'],
      expectedRows: ['gamma↔alpha-timeout', '—↔alpha-success', 'beta↔beta'],
      expectedPairs: ['gamma↔alpha-timeout', 'beta↔beta'],
    },
    {
      description: 'reordered matching inputs',
      baselineInputs: ['alpha', 'beta'],
      candidateInputs: ['beta', 'alpha'],
      expectedRows: ['—↔beta', 'alpha↔alpha', 'beta↔—'],
      expectedPairs: ['alpha↔alpha'],
    },
    {
      description: 'no matching inputs',
      baselineInputs: ['gamma', 'delta'],
      candidateInputs: ['alpha', 'beta', 'charlie'],
      expectedRows: ['gamma↔alpha', 'delta↔beta', '—↔charlie'],
      expectedPairs: ['gamma↔alpha', 'delta↔beta'],
    },
  ])(
    'aligns repeated sibling spans with $description',
    ({ baselineInputs, candidateInputs, expectedRows, expectedPairs }) => {
      const baselineNodes = baselineInputs.map((inputs, index) => {
        const node = createComparisonNode(`baseline-${index}`, 'search');
        node.inputs = inputs;
        return node;
      });
      const candidateNodes = candidateInputs.map((inputs, index) => {
        const node = createComparisonNode(`candidate-${index}`, 'search');
        node.inputs = inputs;
        return node;
      });

      const forest = buildModelTraceComparisonForest(baselineNodes, candidateNodes);
      const displayedRows = forest.topLevelNodes.map((displayNode) => {
        const displayKey = String(displayNode.key);
        if (forest.comparisonNodeRoleMap[displayKey] === 'candidate') {
          return `—↔${String(displayNode.inputs)}`;
        }
        const candidateNode = forest.comparisonNodeMap[displayKey];
        return `${String(displayNode.inputs)}↔${candidateNode ? String(candidateNode.inputs) : '—'}`;
      });
      expect(displayedRows).toEqual(expectedRows);

      const baselineNodesByKey = Object.fromEntries(baselineNodes.map((node) => [String(node.key), node]));
      const { baselineToCandidate } = pairModelTraceSpanTrees(baselineNodes, candidateNodes);
      const pairs = Object.entries(baselineToCandidate).map(
        ([baselineKey, candidateNode]) =>
          `${String(baselineNodesByKey[baselineKey].inputs)}↔${String(candidateNode.inputs)}`,
      );
      expect(pairs).toEqual(expectedPairs);
    },
  );
});

describe('buildModelTraceComparisonForest at scale', () => {
  const createLlmSiblings = (side: string, count: number) =>
    Array.from({ length: count }, (_, index) => {
      const node = createComparisonNode(`${side}-${index}`, 'llm');
      node.inputs = {
        messages: Array.from({ length: 20 }, (__, turn) => ({
          role: 'user',
          content: `turn ${turn} ${'x'.repeat(200)}`,
        })),
      };
      return node;
    });

  it('aligns 1,000 same-name siblings with identical inputs on each side quickly', () => {
    const start = performance.now();
    const forest = buildModelTraceComparisonForest(
      createLlmSiblings('baseline', 1000),
      createLlmSiblings('candidate', 1000),
    );

    expect(performance.now() - start).toBeLessThan(2000);
    expect(forest.topLevelNodes).toHaveLength(1000);
    expect(forest.comparisonNodeMap['baseline-999'].key).toBe('candidate-999');
  });

  it('anchors inputs that differ only in key order', () => {
    const baselineNode = createComparisonNode('baseline-0', 'search');
    baselineNode.inputs = { query: 'alpha', limit: 5 };
    const candidateInsert = createComparisonNode('candidate-0', 'search');
    candidateInsert.inputs = { query: 'gamma' };
    const candidateNode = createComparisonNode('candidate-1', 'search');
    candidateNode.inputs = { limit: 5, query: 'alpha' };

    const { baselineToCandidate } = pairModelTraceSpanTrees([baselineNode], [candidateInsert, candidateNode]);

    expect(baselineToCandidate['baseline-0']).toBe(candidateNode);
  });

  it('pairs siblings by position when there are too many to align by inputs', () => {
    const baselineNodes = createLlmSiblings('baseline', 1001);
    const candidateNodes = createLlmSiblings('candidate', 1001);
    candidateNodes[0].inputs = { query: 'inserted' };

    const { baselineToCandidate } = pairModelTraceSpanTrees(baselineNodes, candidateNodes);

    expect(baselineToCandidate['baseline-0'].key).toBe('candidate-0');
    expect(baselineToCandidate['baseline-1000'].key).toBe('candidate-1000');
  });
});

describe('getModelTraceTimelineRange', () => {
  it('spans both sides of a comparison when the candidate runs longer', () => {
    const baselineRoot = createComparisonNode('baseline-root', 'root');
    const candidateRoot = { ...createComparisonNode('candidate-root', 'root'), start: 0, end: 5 };
    const { topLevelNodes, comparisonNodeMap } = buildModelTraceComparisonForest([baselineRoot], [candidateRoot]);

    expect(getModelTraceTimelineRange(topLevelNodes, comparisonNodeMap)).toEqual({
      traceStartTime: 0,
      traceEndTime: 5,
    });
    expect(getModelTraceTimelineRange([baselineRoot], {})).toEqual({ traceStartTime: 0, traceEndTime: 1 });
  });
});

describe('parseTraceToTree', () => {
  it('should parse a trace into an MLflowSpanNode', () => {
    const rootNode = parseModelTraceToTree(MOCK_TRACE);

    expect(rootNode).toBeDefined();
    expect(rootNode).toEqual(
      expect.objectContaining({
        key: 'document-qa-chain',
        title: 'document-qa-chain',
        children: [
          expect.objectContaining({
            key: '_generate_response',
            title: '_generate_response',
            children: [
              expect.objectContaining({
                key: 'rephrase_chat_to_queue',
                title: 'rephrase_chat_to_queue',
              }),
            ],
          }),
        ],
      }),
    );
  });

  it('should return null if the trace has no spans', () => {
    const rootNode = parseModelTraceToTree({
      ...MOCK_TRACE,
      trace_data: {
        spans: [],
      },
    });

    expect(rootNode).toBeNull();
  });

  it('should sort children by start time when they are out of order', () => {
    const commonSpanParts = {
      span_type: 'TEST',
      status: {
        description: 'OK' as const,
        status_code: 1 as const,
      },
      events: [],
    };

    // Create a trace with children in reverse chronological order
    const outOfOrderSpans = [
      {
        ...commonSpanParts,
        attributes: {
          'mlflow.spanInputs': JSON.stringify({ query: 'root-input' }),
          'mlflow.spanOutputs': JSON.stringify({ response: 'root-output' }),
          'mlflow.spanType': JSON.stringify(ModelSpanType.CHAIN),
        },
        context: { span_id: 'root', trace_id: '1' },
        parent_id: null,
        name: 'root',
        start_time: 0,
        end_time: 100 * 1e9,
      },
      // Child 3 - starts at 50s
      {
        ...commonSpanParts,
        attributes: {
          'mlflow.spanInputs': JSON.stringify({ query: 'child3-input' }),
          'mlflow.spanOutputs': JSON.stringify({ response: 'child3-output' }),
          'mlflow.spanType': JSON.stringify(ModelSpanType.LLM),
        },
        context: { span_id: 'child3', trace_id: '1' },
        parent_id: 'root',
        name: 'child3',
        start_time: 50 * 1e9,
        end_time: 60 * 1e9,
      },
      // Child 1 - starts at 10s (earliest)
      {
        ...commonSpanParts,
        attributes: {
          'mlflow.spanInputs': JSON.stringify({ query: 'child1-input' }),
          'mlflow.spanOutputs': JSON.stringify({ response: 'child1-output' }),
          'mlflow.spanType': JSON.stringify(ModelSpanType.LLM),
        },
        context: { span_id: 'child1', trace_id: '1' },
        parent_id: 'root',
        name: 'child1',
        start_time: 10 * 1e9,
        end_time: 20 * 1e9,
      },
      // Child 2 - starts at 30s
      {
        ...commonSpanParts,
        attributes: {
          'mlflow.spanInputs': JSON.stringify({ query: 'child2-input' }),
          'mlflow.spanOutputs': JSON.stringify({ response: 'child2-output' }),
          'mlflow.spanType': JSON.stringify(ModelSpanType.LLM),
        },
        context: { span_id: 'child2', trace_id: '1' },
        parent_id: 'root',
        name: 'child2',
        start_time: 30 * 1e9,
        end_time: 40 * 1e9,
      },
    ];

    const rootNode = parseModelTraceToTree({
      ...MOCK_TRACE,
      trace_data: { spans: outOfOrderSpans },
    });

    expect(rootNode).toBeDefined();
    expect(rootNode?.children).toHaveLength(3);
    // Verify children are sorted by start time: child1 (10s), child2 (30s), child3 (50s)
    expect(rootNode?.children?.[0].key).toBe('child1');
    expect(rootNode?.children?.[1].key).toBe('child2');
    expect(rootNode?.children?.[2].key).toBe('child3');
  });
});

describe('parseModelTraceToTreeWithMultipleRoots', () => {
  it('should return empty array if the trace has no spans', () => {
    const rootNodes = parseModelTraceToTreeWithMultipleRoots({
      ...MOCK_V3_TRACE,
      data: {
        spans: [],
      },
    });

    expect(rootNodes).toEqual([]);
  });

  it('should return a single root node for a complete trace', () => {
    const rootNodes = parseModelTraceToTreeWithMultipleRoots(MOCK_V3_TRACE);

    expect(rootNodes).toHaveLength(1);
    expect(rootNodes[0]).toEqual(
      expect.objectContaining({
        key: 'a96bcf7b57a48b3d',
        children: [
          expect.objectContaining({
            key: '31323334',
            children: [
              expect.objectContaining({
                key: '3132333435',
              }),
            ],
          }),
        ],
      }),
    );
  });

  it('should return multiple root nodes for in-progress traces with multiple top-level spans', () => {
    // Simulate an in-progress trace where root span hasn't been emitted yet
    const inProgressTrace = {
      ...MOCK_V3_TRACE,
      data: {
        spans: [
          // Two spans without parent_span_id - simulating multiple roots
          {
            ...MOCK_V3_SPANS[1],
            parent_span_id: '',
          },
          {
            ...MOCK_V3_SPANS[2],
            parent_span_id: '',
          },
        ],
      },
    };

    const rootNodes = parseModelTraceToTreeWithMultipleRoots(inProgressTrace);

    expect(rootNodes).toHaveLength(2);
    expect(rootNodes[0]).toEqual(expect.objectContaining({ key: '31323334' }));
    expect(rootNodes[1]).toEqual(expect.objectContaining({ key: '3132333435' }));
  });

  it('should treat orphaned spans as top-level nodes', () => {
    const traceWithOrphan = {
      ...MOCK_V3_TRACE,
      data: {
        spans: [
          MOCK_V3_SPANS[0],
          {
            ...MOCK_V3_SPANS[1],
            parent_span_id: 'bm9uLWV4aXN0ZW50',
          },
        ],
      },
    };

    const rootNodes = parseModelTraceToTreeWithMultipleRoots(traceWithOrphan);

    expect(rootNodes).toHaveLength(2);
    expect(rootNodes[0].key).toBe('a96bcf7b57a48b3d');
    expect(rootNodes[1].key).toBe('31323334');
  });

  it('should handle traces with only the root span', () => {
    const singleSpanTrace = {
      ...MOCK_V3_TRACE,
      data: { spans: [MOCK_V3_SPANS[0]] },
    };

    const rootNodes = parseModelTraceToTreeWithMultipleRoots(singleSpanTrace);

    expect(rootNodes).toHaveLength(1);
    expect(rootNodes[0]).toEqual(expect.objectContaining({ key: 'a96bcf7b57a48b3d' }));
  });

  it('should calculate span times relative to global start time', () => {
    const rootNodes = parseModelTraceToTreeWithMultipleRoots(MOCK_V3_TRACE);

    expect(rootNodes[0].start).toBe(0);
    expect(rootNodes[0].end).toBeGreaterThan(0);

    const childSpan = rootNodes[0].children?.[0];
    expect(childSpan?.start).toBe(0);
    expect(childSpan?.end).toBeGreaterThan(0);
  });
});

describe('searchTree', () => {
  it('should filter a tree based on a search string', () => {
    const rootNode = parseModelTraceToTree(MOCK_TRACE) as ModelTraceSpanNode;

    const filterState = {
      ...TEST_SPAN_FILTER_STATE,
      showParents: false,
    };

    const { filteredTreeNodes: rephraseNodes } = searchTree(rootNode, 'rephrase', filterState);

    expect(rephraseNodes).toEqual([
      expect.objectContaining({
        key: 'rephrase_chat_to_queue',
        title: 'rephrase_chat_to_queue',
      }),
    ]);

    const { filteredTreeNodes: predictNodes } = searchTree(rootNode, 'predict', filterState);
    expect(predictNodes).toEqual([
      expect.objectContaining({
        key: 'document-qa-chain',
        title: 'document-qa-chain',
        children: [
          expect.objectContaining({
            key: '_generate_response',
            title: '_generate_response',
            // the child of `_generate_response` should be
            // cut out as it does not contain `predict`.
            children: [],
          }),
        ],
      }),
    ]);
  });

  it('should return a list of matches from each node', () => {
    const rootNode = parseModelTraceToTree(MOCK_TRACE) as ModelTraceSpanNode;

    // should match the "response" key in the output of all spans
    // and also the "_generate_response-*" values in the second span
    const { matches: resMatches } = searchTree(rootNode, 'res', TEST_SPAN_FILTER_STATE);

    expect(resMatches).toEqual([
      // first span
      expect.objectContaining({
        section: 'outputs',
        key: 'response',
        isKeyMatch: true,
        matchIndex: 0,
      }),
      // second span
      expect.objectContaining({
        section: 'inputs',
        key: 'query',
        isKeyMatch: false,
        matchIndex: 0,
      }),
      expect.objectContaining({
        section: 'outputs',
        key: 'response',
        isKeyMatch: true,
        matchIndex: 0,
      }),
      expect.objectContaining({
        section: 'outputs',
        key: 'response',
        isKeyMatch: false,
        matchIndex: 0,
      }),
      // last span
      expect.objectContaining({
        section: 'outputs',
        key: 'response',
        isKeyMatch: true,
        matchIndex: 0,
      }),
    ]);

    // should work on attributes as well
    const { matches: predictMatches } = searchTree(rootNode, 'predict', TEST_SPAN_FILTER_STATE);
    expect(predictMatches).toEqual([
      // first span
      expect.objectContaining({
        section: 'attributes',
        key: 'function_name',
        isKeyMatch: false,
        matchIndex: 0,
      }),
      // second span
      expect.objectContaining({
        section: 'attributes',
        key: 'function_name',
        isKeyMatch: false,
        matchIndex: 0,
      }),
    ]);
  });
});

describe('getMatchesFromSpan', () => {
  it('should not crash if a span has any undefined fields', () => {
    const spanNode: ModelTraceSpanNode = {
      key: 'test',
      title: 'test',
      children: [],
      inputs: undefined,
      outputs: undefined,
      attributes: undefined,
      start: 0,
      end: 1,
      type: ModelSpanType.UNKNOWN,
      assessments: [],
      traceId: 'test',
    };

    expect(getMatchesFromSpan(spanNode, 'no-match')).toHaveLength(0);
  });

  it('finds matches in span link attributes', () => {
    const spanNode: ModelTraceSpanNode = {
      key: 'test',
      title: 'test',
      attributes: {},
      links: [
        {
          trace_id: 'tr-linked',
          span_id: 'linked-span',
          attributes: { relationship: 'triggered_by' },
        },
      ],
      start: 0,
      end: 1,
      type: ModelSpanType.UNKNOWN,
      assessments: [],
      traceId: 'test',
    };

    expect(getMatchesFromSpan(spanNode, 'relationship')).toEqual([
      expect.objectContaining({ section: 'links', key: 'link-0-relationship', isKeyMatch: true }),
    ]);
    expect(getMatchesFromSpan(spanNode, 'triggered')).toEqual([
      expect.objectContaining({ section: 'links', key: 'link-0-relationship', isKeyMatch: false }),
    ]);
  });
});

describe('normalizeConversation', () => {
  it('handles a properly formatted input', () => {
    const input = [{ role: 'user', content: 'Hello' }];
    // should be unchanged
    expect(normalizeConversation(input)).toEqual(input);
  });

  it('handles an empty input', () => {
    expect(normalizeConversation(undefined)).toEqual(null);
  });

  it('returns null on unknown roles', () => {
    // openai format
    expect(normalizeConversation({ messages: [{ role: 'unknown', content: 'Hello' }] })).toBeNull();

    // langchain format
    expect(normalizeConversation({ messages: [{ type: 'unknown', content: 'Hello' }] })).toBeNull();
  });

  it('returns null if tools have no function name', () => {
    expect(
      normalizeConversation({
        messages: [{ role: 'assistant', tool_calls: [{ id: 'hello', type: 'yay' }] }],
      }),
    ).toBeNull();
  });

  it('normalizes OpenAI Responses API output without explicit messageFormat', () => {
    const responsesOutput = {
      object: 'response',
      output: [
        {
          type: 'function_call',
          id: 'fc_1',
          call_id: 'call_1',
          name: 'my_tool',
          arguments: '{"key": "value"}',
        },
        {
          type: 'function_call_output',
          call_id: 'call_1',
          output: 'tool result',
        },
        {
          type: 'message',
          id: 'msg_1',
          content: [{ type: 'output_text', text: 'Hello from assistant' }],
          role: 'assistant',
        },
      ],
    };

    const result = normalizeConversation(responsesOutput);
    expect(result).not.toBeNull();
    expect(result).toHaveLength(3);
    expect(result![0]).toEqual(
      expect.objectContaining({
        role: 'assistant',
        tool_calls: [
          expect.objectContaining({
            id: 'call_1',
            function: expect.objectContaining({ name: 'my_tool' }),
          }),
        ],
      }),
    );
    expect(result![1]).toEqual(
      expect.objectContaining({ role: 'tool', tool_call_id: 'call_1', content: 'tool result' }),
    );
    expect(result![2]).toEqual(expect.objectContaining({ role: 'assistant', content: 'Hello from assistant' }));
  });
});

describe('isModelTraceChatTool', () => {
  it('should return true if the object conforms to the tool spec', () => {
    // minimally, all the object needs is a type and a function name
    const tool1 = {
      type: 'function',
      function: {
        name: 'test',
      },
    };

    const tool2 = {
      type: 'function',
      function: {
        name: 'test',
        description: 'test',
        parameters: {
          properties: {
            test: {},
          },
        },
      },
    };

    const tool3 = {
      type: 'function',
      function: {
        name: 'test',
        description: 'test',
        parameters: {
          properties: {
            test: {
              type: 'test',
              description: 'test',
              enum: ['test'],
            },
          },
          required: ['test'],
        },
      },
    };

    // JSON Schema allows `type` to be an array of strings for nullable/union
    // types (e.g. ["number", "null"]).
    const tool4 = {
      type: 'function',
      function: {
        name: 'test',
        description: 'test',
        parameters: {
          properties: {
            startLine: {
              type: ['number', 'null'],
              description: 'test',
            },
            omitLineNumbers: {
              type: ['boolean', 'null'],
            },
          },
          required: ['startLine'],
        },
      },
    };

    expect([tool1, tool2, tool3, tool4].every(isModelTraceChatTool)).toBe(true);
  });

  it('should return false if the object does not conform to the tool spec', () => {
    // no `function` key at top level
    const tool1 = {
      type: 'invalid',
      invalid: {
        name: 'test',
      },
    };

    // no name within `function`
    const tool2 = {
      type: 'function',
      function: {
        notName: 'test',
      },
    };

    // enum is not an array
    const tool3 = {
      type: 'function',
      function: {
        name: 'test',
        parameters: {
          properties: {
            test: {
              enum: 'test',
            },
          },
          required: ['test'],
        },
      },
    };

    // required is not an array
    const tool4 = {
      type: 'function',
      function: {
        name: 'test',
        parameters: {
          properties: {
            test: {},
          },
          required: 'test',
        },
      },
    };

    // `type` is an array containing a non-string element
    const tool5 = {
      type: 'function',
      function: {
        name: 'test',
        parameters: {
          properties: {
            test: {
              type: ['number', 42],
            },
          },
        },
      },
    };

    expect([tool1, tool2, tool3, tool4, tool5].every((tool) => !isModelTraceChatTool(tool))).toBe(true);
  });
});

describe('normalizeNewSpanData', () => {
  it('preserves span links', () => {
    const links = [{ trace_id: 'tr-linked', span_id: 'linked-span', attributes: { relationship: 'follows_from' } }];
    const span = { ...MOCK_V3_SPANS[0], links };

    const normalized = normalizeNewSpanData(span, 0, 0, [], {}, 'tr-current');

    expect(normalized.links).toEqual(links);
  });

  it('should process messages and tools if not contained in attributes', () => {
    const modifiedChatInput = {
      ...MOCK_CHAT_TOOL_CALL_SPAN,
      attributes: {
        ...MOCK_CHAT_TOOL_CALL_SPAN.attributes,
        'mlflow.chat.messages': undefined,
        'mlflow.chat.tools': undefined,
      },
    };

    const normalized = normalizeNewSpanData(modifiedChatInput, 0, 0, [], {}, '');

    const inputMessages = MOCK_OPENAI_CHAT_INPUT.messages;
    const outputMessage = MOCK_OPENAI_CHAT_OUTPUT.choices[0].message;
    const messages = ([...inputMessages, outputMessage] as ModelTraceChatMessage[]).map(prettyPrintChatMessage);
    expect(normalized.chatMessages).toEqual(messages);
    expect(normalized.chatTools).toEqual(MOCK_OPENAI_CHAT_INPUT.tools);
  });

  it('orders a PydanticAI first turn with a system prompt and does not repeat the user prompt', () => {
    const span = {
      ...MOCK_CHAT_TOOL_CALL_SPAN,
      name: 'Agent.run',
      attributes: {
        'mlflow.spanType': JSON.stringify('AGENT'),
        'mlflow.spanInputs': JSON.stringify({ user_prompt: 'What is MLflow?' }),
        'mlflow.spanOutputs': JSON.stringify({
          output: 'A platform.',
          _new_messages_serialized: [
            {
              kind: 'request',
              parts: [
                { part_kind: 'system-prompt', content: 'Be concise.' },
                { part_kind: 'user-prompt', content: 'What is MLflow?' },
              ],
            },
            { kind: 'response', parts: [{ part_kind: 'text', content: 'A platform.' }] },
          ],
        }),
        'mlflow.message.format': JSON.stringify('pydantic_ai'),
      },
    };

    const normalized = normalizeNewSpanData(span, 0, 0, [], {}, '');

    expect(normalized.chatMessages?.map((message) => [message.role, message.content])).toEqual([
      ['system', 'Be concise.'],
      ['user', 'What is MLflow?'],
      ['assistant', 'A platform.'],
    ]);
  });

  it('keeps PydanticAI retry feedback in the conversation', () => {
    const span = {
      ...MOCK_CHAT_TOOL_CALL_SPAN,
      name: 'Agent.run',
      attributes: {
        'mlflow.spanType': JSON.stringify('AGENT'),
        'mlflow.spanInputs': JSON.stringify({ user_prompt: 'Give me JSON' }),
        'mlflow.spanOutputs': JSON.stringify({
          output: '{"ok": true}',
          _new_messages_serialized: [
            { kind: 'request', parts: [{ part_kind: 'user-prompt', content: 'Give me JSON' }] },
            { kind: 'response', parts: [{ part_kind: 'text', content: 'not json' }] },
            { kind: 'request', parts: [{ part_kind: 'retry-prompt', content: 'Output must be valid JSON' }] },
            { kind: 'response', parts: [{ part_kind: 'text', content: '{"ok": true}' }] },
          ],
        }),
        'mlflow.message.format': JSON.stringify('pydantic_ai'),
      },
    };

    const normalized = normalizeNewSpanData(span, 0, 0, [], {}, '');

    expect(normalized.chatMessages?.map((message) => message.role)).toEqual(['user', 'assistant', 'user', 'assistant']);
    expect(normalized.chatMessages?.[2].content).toContain('Output must be valid JSON');
  });

  it('keeps a large int64-range numeric-string attribute as-is in the displayed attributes', () => {
    // 2051281657916407550 is well beyond IEEE-754 double precision; JSON.parse would otherwise
    // silently round it, corrupting the value shown on the Attributes tab.
    const span = {
      ...MOCK_CHAT_TOOL_CALL_SPAN,
      attributes: {
        ...MOCK_CHAT_TOOL_CALL_SPAN.attributes,
        'custom.large_id': '2051281657916407550',
      },
    };

    const normalized = normalizeNewSpanData(span, 0, 0, [], {}, '');

    expect((normalized.attributes as Record<string, unknown>)?.['custom.large_id']).toBe('2051281657916407550');
  });

  it('should keep the valid tools from mlflow.chat.tools when some are malformed', () => {
    const validTool1 = {
      type: 'function',
      function: {
        name: 'valid_one',
        parameters: {
          properties: {
            path_prefix: { type: ['string', 'null'] },
          },
        },
      },
    };
    const invalidTool = {
      type: 'function',
      function: {
        // missing name -> not a valid tool
        description: 'invalid',
      },
    };
    const validTool2 = {
      type: 'function',
      function: {
        name: 'valid_two',
      },
    };

    const span = {
      ...MOCK_CHAT_TOOL_CALL_SPAN,
      attributes: {
        ...MOCK_CHAT_TOOL_CALL_SPAN.attributes,
        'mlflow.chat.tools': JSON.stringify([validTool1, invalidTool, validTool2]),
      },
    };

    const normalized = normalizeNewSpanData(span, 0, 0, [], {}, '');

    // a single malformed tool should not drop the entire list
    expect(normalized.chatTools).toEqual([validTool1, validTool2]);
  });

  it('should fall back to input tools when all mlflow.chat.tools are malformed', () => {
    const span = {
      ...MOCK_CHAT_TOOL_CALL_SPAN,
      attributes: {
        ...MOCK_CHAT_TOOL_CALL_SPAN.attributes,
        'mlflow.chat.tools': JSON.stringify([{ type: 'function', function: { description: 'no name' } }]),
      },
    };

    const normalized = normalizeNewSpanData(span, 0, 0, [], {}, '');

    expect(normalized.chatTools).toEqual(MOCK_OPENAI_CHAT_INPUT.tools);
  });

  it('should use mlflow.chat.messages attribute when present and properly formatted', () => {
    const chatMessages: RawModelTraceChatMessage[] = [
      {
        role: 'user',
        content: 'Hello, how are you?',
      },
      {
        role: 'assistant',
        content: 'I am doing well, thank you for asking!',
      },
    ];

    const spanWithChatMessages = {
      ...MOCK_CHAT_TOOL_CALL_SPAN,
      attributes: {
        ...MOCK_CHAT_TOOL_CALL_SPAN.attributes,
        // this is intentionally different from mock span data
        // so we can test that the attribute is used instead of
        // the inputs and outputs
        'mlflow.chat.messages': JSON.stringify(chatMessages),
      },
    };

    const normalized = normalizeNewSpanData(spanWithChatMessages, 0, 0, [], {}, '');

    // Should use the messages from mlflow.chat.messages attribute
    expect(normalized.chatMessages).toEqual(chatMessages.map(prettyPrintChatMessage));
  });

  it('should rely on input output parsing if chat attribute is malformed', () => {
    const spanWithChatMessages = {
      ...MOCK_CHAT_TOOL_CALL_SPAN,
      attributes: {
        ...MOCK_CHAT_TOOL_CALL_SPAN.attributes,
        'mlflow.chat.messages': JSON.stringify('invalid chat format'),
      },
    };

    const normalized = normalizeNewSpanData(spanWithChatMessages, 0, 0, [], {}, '');

    const inputMessages = MOCK_OPENAI_CHAT_INPUT.messages;
    const outputMessage = MOCK_OPENAI_CHAT_OUTPUT.choices[0].message;
    const messages = ([...inputMessages, outputMessage] as ModelTraceChatMessage[]).map(prettyPrintChatMessage);
    expect(normalized.chatMessages).toEqual(messages);
  });

  it('return undefined chat messages when either input or output is not chat', () => {
    const inputs = {
      messages: [
        {
          content: 'input',
          role: 'user',
        },
      ],
    };

    const modifiedChatInput = {
      ...MOCK_CHAT_TOOL_CALL_SPAN,
      attributes: {
        ...MOCK_CHAT_TOOL_CALL_SPAN.attributes,
        'mlflow.spanInputs': inputs,
        'mlflow.spanOutputs': {},
        'mlflow.chat.messages': undefined,
        'mlflow.chat.tools': undefined,
      },
    };

    const normalized = normalizeNewSpanData(modifiedChatInput, 0, 0, [], {}, '');

    expect(normalized.chatMessages).toBeUndefined();
  });

  it('should wrap plain string output as assistant message when inputs are chat messages', () => {
    const inputs = {
      messages: [
        {
          content: 'Hello!',
          role: 'user',
        },
      ],
    };

    const span = {
      ...MOCK_CHAT_TOOL_CALL_SPAN,
      attributes: {
        ...MOCK_CHAT_TOOL_CALL_SPAN.attributes,
        'mlflow.spanInputs': inputs,
        'mlflow.spanOutputs': 'Hi there, how can I help you?',
        'mlflow.chat.messages': undefined,
        'mlflow.chat.tools': undefined,
      },
    };

    const normalized = normalizeNewSpanData(span, 0, 0, [], {}, '');

    expect(normalized.chatMessages).toEqual([
      prettyPrintChatMessage({ role: 'user', content: 'Hello!' }),
      { role: 'assistant', content: 'Hi there, how can I help you?' },
    ]);
  });

  it('should process assessments', () => {
    const rootSpan = MOCK_V3_SPANS[0];
    const childSpan = MOCK_V3_SPANS[1];
    const traceInfo = {
      ...MOCK_TRACE_INFO_V3,
      assessments: [
        MOCK_ROOT_ASSESSMENT,
        MOCK_OVERRIDDING_ASSESSMENT,
        { ...MOCK_SPAN_ASSESSMENT, span_id: decodeSpanId(childSpan.span_id, true) },
      ],
    };
    const assessmentMap = getAssessmentMap(traceInfo);

    const rootNormalized = normalizeNewSpanData(rootSpan, 0, 0, [], assessmentMap, traceInfo.trace_id);
    expect(rootNormalized.assessments).toHaveLength(2);
    expect(rootNormalized.assessments[0]).toEqual(MOCK_ROOT_ASSESSMENT);
    expect(rootNormalized.assessments[1].assessment_id).toEqual(MOCK_OVERRIDDING_ASSESSMENT.assessment_id);
    expect(rootNormalized.assessments[1].overriddenAssessment).toEqual(MOCK_ROOT_ASSESSMENT);

    const childNormalized = normalizeNewSpanData(childSpan, 0, 0, [], assessmentMap, traceInfo.trace_id);
    expect(childNormalized.assessments).toEqual([traceInfo.assessments[2]]);
  });

  it('should sort children by start time', () => {
    const child1: ModelTraceSpanNode = {
      key: 'child1',
      title: 'child1',
      children: [],
      start: 100,
      end: 200,
      inputs: undefined,
      outputs: undefined,
      attributes: {},
      type: ModelSpanType.UNKNOWN,
      assessments: [],
      traceId: 'test',
    };

    const child2: ModelTraceSpanNode = {
      key: 'child2',
      title: 'child2',
      children: [],
      start: 50, // Earlier start time
      end: 150,
      inputs: undefined,
      outputs: undefined,
      attributes: {},
      type: ModelSpanType.UNKNOWN,
      assessments: [],
      traceId: 'test',
    };

    const child3: ModelTraceSpanNode = {
      key: 'child3',
      title: 'child3',
      children: [],
      start: 75, // Middle start time
      end: 125,
      inputs: undefined,
      outputs: undefined,
      attributes: {},
      type: ModelSpanType.UNKNOWN,
      assessments: [],
      traceId: 'test',
    };

    // Pass children in non-chronological order
    const outOfOrderChildren = [child1, child2, child3];

    const normalized = normalizeNewSpanData(MOCK_CHAT_TOOL_CALL_SPAN, 0, 0, outOfOrderChildren, {}, '');

    // Verify children are sorted: child2 (50), child3 (75), child1 (100)
    expect(normalized.children).toHaveLength(3);
    expect(normalized.children?.[0].key).toBe('child2');
    expect(normalized.children?.[1].key).toBe('child3');
    expect(normalized.children?.[2].key).toBe('child1');
  });

  it('should extract model name from mlflow.llm.model attribute', () => {
    const spanWithModel: ModelTraceSpanV3 = {
      ...MOCK_V3_SPANS[0],
      attributes: {
        ...MOCK_V3_SPANS[0].attributes,
        'mlflow.llm.model': 'gpt-4o-mini',
      },
    };

    const normalized = normalizeNewSpanData(spanWithModel, 0, 0, [], {}, '');
    expect(normalized.modelName).toBe('gpt-4o-mini');
  });

  it('should extract cost from mlflow.llm.cost attribute', () => {
    const spanWithCost: ModelTraceSpanV3 = {
      ...MOCK_V3_SPANS[0],
      attributes: {
        ...MOCK_V3_SPANS[0].attributes,
        'mlflow.llm.cost': JSON.stringify({
          input_cost: 0.001,
          output_cost: 0.002,
          total_cost: 0.003,
        }),
      },
    };

    const normalized = normalizeNewSpanData(spanWithCost, 0, 0, [], {}, '');
    expect(normalized.cost).toEqual({
      input_cost: 0.001,
      output_cost: 0.002,
      total_cost: 0.003,
    });
  });

  it('should extract token usage from the MLflow standard attribute before OTel attributes', () => {
    const spanWithTokenUsage: ModelTraceSpanV3 = {
      ...MOCK_V3_SPANS[0],
      attributes: {
        ...MOCK_V3_SPANS[0].attributes,
        'mlflow.chat.tokenUsage': JSON.stringify({
          input_tokens: 100,
          output_tokens: 50,
          total_tokens: 150,
        }),
        'gen_ai.usage.input_tokens': 999,
        'gen_ai.usage.output_tokens': 888,
      },
    };

    const normalized = normalizeNewSpanData(spanWithTokenUsage, 0, 0, [], {}, '');
    expect(normalized.tokenUsage).toEqual({
      input_tokens: 100,
      output_tokens: 50,
      total_tokens: 150,
    });
  });

  it('should fall back to OTel GenAI token usage attributes', () => {
    const spanWithTokenUsage: ModelTraceSpanV3 = {
      ...MOCK_V3_SPANS[0],
      attributes: {
        ...MOCK_V3_SPANS[0].attributes,
        'gen_ai.usage.input_tokens': '52',
        'gen_ai.usage.output_tokens': '147',
        'gen_ai.usage.cache_read_input_tokens': '30',
      },
    };

    const normalized = normalizeNewSpanData(spanWithTokenUsage, 0, 0, [], {}, '');
    expect(normalized.tokenUsage).toEqual({
      input_tokens: 52,
      output_tokens: 147,
      total_tokens: 199,
      cache_read_input_tokens: 30,
    });
  });

  it('should not infer token usage from provider response payloads', () => {
    const normalized = normalizeNewSpanData(MOCK_CHAT_TOOL_CALL_SPAN, 0, 0, [], {}, '');
    expect(normalized.tokenUsage).toBeUndefined();
  });

  it('should return undefined cost when mlflow.llm.cost is malformed', () => {
    const spanWithMalformedCost: ModelTraceSpanV3 = {
      ...MOCK_V3_SPANS[0],
      attributes: {
        ...MOCK_V3_SPANS[0].attributes,
        'mlflow.llm.cost': JSON.stringify({ invalid: 'format' }),
      },
    };

    const normalized = normalizeNewSpanData(spanWithMalformedCost, 0, 0, [], {}, '');
    expect(normalized.cost).toBeUndefined();
  });

  it('should return undefined model and cost when attributes are not present', () => {
    const normalized = normalizeNewSpanData(MOCK_V3_SPANS[0], 0, 0, [], {}, '');
    expect(normalized.modelName).toBeUndefined();
    expect(normalized.cost).toBeUndefined();
  });

  describe('MCP server attributes', () => {
    const normalizeWithAttributes = (attributes: Record<string, string>) =>
      normalizeNewSpanData(
        { ...MOCK_V3_SPANS[0], attributes: { ...MOCK_V3_SPANS[0].attributes, ...attributes } },
        0,
        0,
        [],
        {},
        '',
      );

    const SERVER_NAME = { 'mlflow.mcp.server.name': JSON.stringify('com.example/weather') };
    const VERSION = { 'mlflow.mcp.server.version': JSON.stringify('1.0.0') };
    const TOOL = { 'mlflow.mcp.tool.name': JSON.stringify('forecast') };

    it.each([
      {
        name: 'the server name, version and tool',
        attributes: { ...SERVER_NAME, ...VERSION, ...TOOL },
        expected: { name: 'com.example/weather', version: '1.0.0', tool: 'forecast' },
      },
      {
        name: 'the server name and tool, without a version',
        attributes: { ...SERVER_NAME, ...TOOL },
        expected: { name: 'com.example/weather', tool: 'forecast' },
      },
      {
        name: 'the server name and version, without a tool',
        attributes: { ...SERVER_NAME, ...VERSION },
        expected: { name: 'com.example/weather', version: '1.0.0' },
      },
      {
        name: 'the server name and tool, without a version stored as a number',
        attributes: { ...SERVER_NAME, 'mlflow.mcp.server.version': '1.0', ...TOOL },
        expected: { name: 'com.example/weather', tool: 'forecast' },
      },
    ])('reads $name', ({ attributes, expected }) => {
      const normalized = normalizeWithAttributes(attributes);

      expect(normalized.mcpServer).toEqual(expected);
      expect(normalized.attributes).not.toHaveProperty(['mlflow.mcp.server.name']);
    });

    // Stored spans JSON-encode MCP attributes, while `traces/get` returns them as literal OTLP values.
    const RECORDED_VALUES = ['1.0.0', '1.0', '2', 'true', 'null', '[]', '"quoted"'];

    const parseMcpServer = (attributes: Record<string, string> | { key: string; value: { string_value: string } }[]) =>
      parseModelTraceToTree({ ...MOCK_V3_TRACE, data: { spans: [{ ...MOCK_V3_SPANS[0], attributes }] } })?.mcpServer;

    it.each(RECORDED_VALUES)('reads a stored version and tool of %j as recorded', (value) => {
      const mcpServer = parseMcpServer({
        ...SERVER_NAME,
        'mlflow.mcp.server.version': JSON.stringify(value),
        'mlflow.mcp.tool.name': JSON.stringify(value),
      });

      expect(mcpServer).toEqual({ name: 'com.example/weather', version: value, tool: value });
    });

    it.each(RECORDED_VALUES)('reads an OTLP version and tool of %j as recorded', (value) => {
      const mcpServer = parseMcpServer([
        { key: 'mlflow.mcp.server.name', value: { string_value: 'com.example/weather' } },
        { key: 'mlflow.mcp.server.version', value: { string_value: value } },
        { key: 'mlflow.mcp.tool.name', value: { string_value: value } },
      ]);

      expect(mcpServer).toEqual({ name: 'com.example/weather', version: value, tool: value });
    });

    it.each([
      { name: 'without MCP attributes', attributes: {} },
      {
        name: 'when the server name is empty',
        attributes: { 'mlflow.mcp.server.name': JSON.stringify(''), ...VERSION },
      },
    ])('is undefined $name', ({ attributes }) => {
      expect(normalizeWithAttributes(attributes).mcpServer).toBeUndefined();
    });
  });
});

describe('isRawModelTraceChatMessage', () => {
  it('should allow string content and content parts', () => {
    const messages = [
      {
        content: null,
        role: 'user',
      },
      {
        content: 'string',
        role: 'user',
      },
      {
        content: [
          {
            type: 'text',
            text: 'string',
          },
        ],
        role: 'user',
      },
      {
        content: [
          {
            type: 'text',
            text: 'string',
          },
        ],
        role: 'user',
      },
      {
        content: [
          {
            type: 'text',
            text: 'string',
          },
          {
            type: 'image_url',
            image_url: { url: 'data:image/jpeg;base64,aaa' },
          },
        ],
        role: 'user',
      },
      {
        content: [
          {
            type: 'input_audio',
            input_audio: { format: 'wav', data: 'aaa' },
          },
        ],
        role: 'user',
      },
    ];

    expect(messages.every((message) => isRawModelTraceChatMessage(message))).toBe(true);
  });

  it('should not allow invalid objects', () => {
    const messages = [
      {
        content: null,
        role: 'error',
      },
      {
        content: 5,
        role: 'user',
      },
      {
        content: [
          {
            type: 'text',
            text: 6,
          },
        ],
        role: 'user',
      },
      {
        content: [
          {
            type: 'image_url',
            image_url: { url: null },
          },
        ],
        role: 'user',
      },
      {
        content: [
          {
            type: 'input_audio',
            input_audio: { format: 'error', data: 'aaa' },
          },
        ],
        role: 'user',
      },
    ];

    expect(messages.every((message) => !isRawModelTraceChatMessage(message))).toBe(true);
  });
});

describe('isModelTraceChatMessage', () => {
  it('should allow string content', () => {
    const messages = [
      {
        content: null,
        role: 'user',
      },
      {
        content: 'string',
        role: 'user',
      },
    ];

    expect(messages.every((message) => isModelTraceChatMessage(message))).toBe(true);
  });

  it('should not allow invalid objects and content parts', () => {
    const messages = [
      {
        content: null,
        role: 'error',
      },
      {
        content: 5,
        role: 'user',
      },
      {
        content: [
          {
            type: 'text',
            text: 'string',
          },
        ],
        role: 'user',
      },
      {
        content: [
          {
            type: 'text',
            text: 'string',
          },
          {
            type: 'image_url',
            image_url: { url: 'data:image/jpeg;base64,aaa' },
          },
        ],
        role: 'user',
      },
      {
        content: [
          {
            type: 'input_audio',
            input_audio: { format: 'wav', data: 'aaa' },
          },
        ],
        role: 'user',
      },
    ];

    expect(messages.every((message) => !isModelTraceChatMessage(message))).toBe(true);
  });
});

describe('isModelTrace', () => {
  it.each([MOCK_TRACE_INFO_V2, MOCK_TRACE_INFO_V3])(
    'should return true if the object is a model trace',
    (traceInfo) => {
      expect(
        isModelTrace({
          ...MOCK_TRACE,
          info: traceInfo,
        }),
      ).toBe(true);
    },
  );

  it.each([
    { data: { spans: [] }, info: {} },
    { data: { spans: [] }, info: { request_metadata: [] } },
    { data: { spans: [] }, info: { trace_metadata: [] } },
  ])("should return false if the object doesn't have the required fields", (trace) => {
    expect(isModelTrace(trace)).toBe(false);
  });
});

describe('getDefaultActiveTab', () => {
  it('should return events if the node has exception events', () => {
    const spanWithException: ModelTraceSpanNode = {
      ...MOCK_CHAT_SPAN,
      events: [{ name: 'exception', timestamp: 0, attributes: {} }],
    };
    expect(getDefaultActiveTab(spanWithException)).toBe('events');
  });

  it('should return content if the node has chat messages and inputs or outputs', () => {
    expect(getDefaultActiveTab(MOCK_CHAT_SPAN)).toBe('content');
  });

  it('should return content if the node has inputs or outputs', () => {
    const normalSpan = normalizeNewSpanData(MOCK_V3_SPANS[0], 0, 0, [], {}, '');
    expect(getDefaultActiveTab(normalSpan)).toBe('content');
  });

  it('should return attributes if the node has no chat messages or inputs or outputs', () => {
    const otelSpan = parseModelTraceToTree(MOCK_OTEL_TRACE) as ModelTraceSpanNode;
    expect(getDefaultActiveTab(otelSpan)).toBe('attributes');
  });

  it.each([{}, [], ''])('should return attributes if the node only has an empty payload', (emptyPayload) => {
    expect(
      getDefaultActiveTab({
        ...MOCK_CHAT_SPAN,
        inputs: emptyPayload,
        outputs: undefined,
        chatMessages: undefined,
        chatTools: undefined,
      }),
    ).toBe('attributes');
  });
});

describe('decodeSpanId', () => {
  it('should decode v3 base64 span id when length < 16', () => {
    const base64Id = 'FFJ0+hVpnGg=';
    const result = decodeSpanId(base64Id, true);
    expect(result).toBe('145274fa15699c68');
  });

  it('should return v3 hex span id as-is when length >= 16', () => {
    // 16 character hex string (8 bytes)
    const hexId = '145274fa15699c68';
    const result = decodeSpanId(hexId, true);
    expect(result).toBe('145274fa15699c68');
  });

  it('should decode v2 span id with 0x prefix', () => {
    const spanId = '0x145274fa15699c68';
    const result = decodeSpanId(spanId, false);
    expect(result).toBe('145274fa15699c68');
  });

  it('should return v2 hex span id as-is without prefix', () => {
    const spanId = '145274fa15699c68';
    const result = decodeSpanId(spanId, false);
    expect(result).toBe('145274fa15699c68');
  });

  it('should return empty string for null or undefined span id', () => {
    expect(decodeSpanId(null, true)).toBe('');
    expect(decodeSpanId(undefined, true)).toBe('');
    expect(decodeSpanId(null, false)).toBe('');
    expect(decodeSpanId(undefined, false)).toBe('');
  });
});

describe('getTotalTokens', () => {
  it('should return the total tokens from the trace metadata', () => {
    expect(getTotalTokens(MOCK_TRACE_INFO_V3)).toBe(300);
  });

  it('should return null if the trace metadata is not present', () => {
    expect(getTotalTokens({ ...MOCK_TRACE_INFO_V3, trace_metadata: undefined })).toBeNull();
  });

  it('should return null if the trace metadata is not a valid JSON object', () => {
    expect(
      getTotalTokens({
        ...MOCK_TRACE_INFO_V3,
        trace_metadata: { 'mlflow.trace.tokenUsage': 'invalid' },
      }),
    ).toBeNull();
  });
});

describe('getTraceCost', () => {
  it('should return the cost breakdown from the trace metadata', () => {
    const traceInfoWithCost = {
      ...MOCK_TRACE_INFO_V3,
      trace_metadata: {
        ...MOCK_TRACE_INFO_V3.trace_metadata,
        'mlflow.trace.cost': '{"input_cost": 0.001, "output_cost": 0.002, "total_cost": 0.003}',
      },
    };
    expect(getTraceCost(traceInfoWithCost)).toEqual({
      input_cost: 0.001,
      output_cost: 0.002,
      total_cost: 0.003,
    });
  });

  it('should return empty object if cost metadata is not present', () => {
    expect(getTraceCost(MOCK_TRACE_INFO_V3)).toEqual({});
  });

  it('should return empty object if trace metadata is not present', () => {
    expect(getTraceCost({ ...MOCK_TRACE_INFO_V3, trace_metadata: undefined })).toEqual({});
  });

  it('should return undefined if cost metadata is invalid JSON', () => {
    const traceInfoWithInvalidCost = {
      ...MOCK_TRACE_INFO_V3,
      trace_metadata: {
        ...MOCK_TRACE_INFO_V3.trace_metadata,
        'mlflow.trace.cost': 'invalid',
      },
    };
    expect(getTraceCost(traceInfoWithInvalidCost)).toBeUndefined();
  });

  it('should handle cost metadata with very small values', () => {
    const traceInfoWithSmallCost = {
      ...MOCK_TRACE_INFO_V3,
      trace_metadata: {
        ...MOCK_TRACE_INFO_V3.trace_metadata,
        'mlflow.trace.cost': '{"input_cost": 0.000022, "output_cost": 0.000028, "total_cost": 0.00005}',
      },
    };
    expect(getTraceCost(traceInfoWithSmallCost)).toEqual({
      input_cost: 0.000022,
      output_cost: 0.000028,
      total_cost: 0.00005,
    });
  });
});

describe('convertOtelAttributesToMap', () => {
  it('should return unchanged span if attributes do not use key-value array format', () => {
    const modelTraceSpan = {
      span_id: '1',
      attributes: {
        key1: 'value1',
        key2: 'value2',
      },
    } as any;

    const result = convertOtelAttributesToMap(modelTraceSpan);
    expect(result).toEqual(modelTraceSpan);
  });

  it('should return unchanged span if attributes is empty', () => {
    const modelTraceSpan = {
      span_id: '1',
      attributes: {},
    } as any;

    const result = convertOtelAttributesToMap(modelTraceSpan);
    expect(result).toEqual(modelTraceSpan);
  });

  it('should return unchanged span if attributes is undefined', () => {
    const modelTraceSpan = {
      span_id: '1',
    } as any;

    const result = convertOtelAttributesToMap(modelTraceSpan);
    expect(result).toEqual(modelTraceSpan);
  });

  it('should convert key-value array attributes to map format', () => {
    const modelTraceSpan = {
      span_id: '1',
      name: 'test_span',
      attributes: [
        { key: 'string_attr', value: { string_value: 'test string' } },
        { key: 'bool_attr', value: { bool_value: true } },
        { key: 'int_attr', value: { int_value: 42 } },
        { key: 'double_attr', value: { double_value: 3.14 } },
      ],
    } as any;

    const result = convertOtelAttributesToMap(modelTraceSpan);

    expect(result).toEqual({
      span_id: '1',
      name: 'test_span',
      attributes: {
        string_attr: 'test string',
        bool_attr: true,
        int_attr: 42,
        double_attr: 3.14,
      },
    });
  });

  it('should convert span with key-value array attributes', () => {
    const modelTraceSpan = {
      span_id: '1',
      attributes: [{ key: 'converted_attr', value: { string_value: 'converted' } }],
    } as any;

    const result = convertOtelAttributesToMap(modelTraceSpan);

    expect(result).toEqual({
      span_id: '1',
      attributes: {
        converted_attr: 'converted',
      },
    });
  });

  it('should skip attributes without key or value', () => {
    const modelTraceSpan = {
      span_id: '1',
      attributes: [
        { key: 'valid_attr', value: { string_value: 'valid' } },
        { key: '', value: { string_value: 'no key' } },
        { key: 'no_value' },
        { value: { string_value: 'no key prop' } },
        { key: 'another_valid', value: { bool_value: false } },
      ],
    } as any;

    const result = convertOtelAttributesToMap(modelTraceSpan);

    expect(result).toEqual({
      span_id: '1',
      attributes: {
        valid_attr: 'valid',
        another_valid: false,
      },
    });
  });

  it('should handle unknown value types by returning the value as-is', () => {
    const modelTraceSpan = {
      span_id: '1',
      attributes: [
        { key: 'unknown_type', value: { custom_field: 'custom_value' } },
        { key: 'primitive_value', value: 'direct_string' },
      ],
    } as any;

    const result = convertOtelAttributesToMap(modelTraceSpan);

    expect(result).toEqual({
      span_id: '1',
      attributes: {
        unknown_type: { custom_field: 'custom_value' },
        primitive_value: 'direct_string',
      },
    });
  });

  it('should preserve other span properties unchanged', () => {
    const modelTraceSpan = {
      span_id: '1',
      parent_id: 'parent',
      name: 'span_name',
      start_time: '2023-01-01T00:00:00Z',
      end_time: '2023-01-01T00:01:00Z',
      status: 'OK',
      attributes: [{ key: 'converted', value: { string_value: 'value' } }],
      events: [],
      links: [],
    } as any;

    const result = convertOtelAttributesToMap(modelTraceSpan);

    expect(result).toEqual({
      span_id: '1',
      parent_id: 'parent',
      name: 'span_name',
      start_time: '2023-01-01T00:00:00Z',
      end_time: '2023-01-01T00:01:00Z',
      status: 'OK',
      attributes: {
        converted: 'value',
      },
      events: [],
      links: [],
    });
  });

  it('should handle events with attributes', () => {
    const modelTraceSpan = {
      span_id: '1',
      events: [{ attributes: [{ key: 'converted', value: { string_value: 'value' } }] }],
    } as any;

    const result = convertOtelAttributesToMap(modelTraceSpan);

    expect(result).toEqual({
      span_id: '1',
      events: [{ attributes: { converted: 'value' } }],
    });
  });

  it('should decode span links and their attributes', () => {
    const modelTraceSpan = {
      span_id: '1',
      links: [
        {
          trace_id: 'AQIDBAUGBwgJCgsMDQ4PEA==',
          span_id: 'AQIDBAUGBwg=',
          attributes: [{ key: 'relationship', value: { string_value: 'follows_from' } }],
        },
      ],
    } as any;

    const result = convertOtelAttributesToMap(modelTraceSpan);

    expect(result.links).toEqual([
      {
        trace_id: 'tr-0102030405060708090a0b0c0d0e0f10',
        span_id: '0102030405060708',
        attributes: { relationship: 'follows_from' },
      },
    ]);
  });

  // Regression: chat inputs/outputs (mlflow.spanInputs / mlflow.spanOutputs) arrive
  // as nested array_value/kvlist_value AnyValue structures. A scalar-only unwrap left
  // them raw, so normalizeConversation could not detect the {role, content} chat shape
  // and the span rendered as a raw OTEL tree instead of pretty chat bubbles.
  it('should recursively decode nested array_value / kvlist_value structures', () => {
    const modelTraceSpan = {
      span_id: '1',
      attributes: [
        {
          key: 'messages',
          value: {
            array_value: {
              values: [
                {
                  kvlist_value: {
                    values: [
                      { key: 'role', value: { string_value: 'user' } },
                      { key: 'content', value: { string_value: 'What is MLflow Tracing?' } },
                    ],
                  },
                },
                {
                  kvlist_value: {
                    values: [
                      { key: 'role', value: { string_value: 'assistant' } },
                      { key: 'content', value: { string_value: 'It is an observability feature.' } },
                    ],
                  },
                },
              ],
            },
          },
        },
      ],
    } as any;

    const result = convertOtelAttributesToMap(modelTraceSpan);

    expect(result).toEqual({
      span_id: '1',
      attributes: {
        messages: [
          { role: 'user', content: 'What is MLflow Tracing?' },
          { role: 'assistant', content: 'It is an observability feature.' },
        ],
      },
    });
  });
});

describe('isSessionLevelAssessment', () => {
  it('should return true when assessment has session metadata', () => {
    const assessment: Assessment = {
      assessment_id: 'test-1',
      assessment_name: 'Test',
      trace_id: 'trace-1',
      metadata: {
        'mlflow.trace.session': 'session-123',
      },
    } as any;

    expect(isSessionLevelAssessment(assessment)).toBe(true);
  });

  it('should return false when assessment has no session metadata', () => {
    const assessment: Assessment = {
      assessment_id: 'test-1',
      assessment_name: 'Test',
      trace_id: 'trace-1',
      metadata: {
        'other.key': 'value',
      },
    } as any;

    expect(isSessionLevelAssessment(assessment)).toBe(false);
  });

  it('should return false when assessment metadata is empty object', () => {
    const assessment: Assessment = {
      assessment_id: 'test-1',
      assessment_name: 'Test',
      trace_id: 'trace-1',
      metadata: {},
    } as any;

    expect(isSessionLevelAssessment(assessment)).toBe(false);
  });

  it('should return false when assessment has no metadata at all', () => {
    const assessment: Assessment = {
      assessment_id: 'test-1',
      assessment_name: 'Test',
      trace_id: 'trace-1',
    } as any;

    expect(isSessionLevelAssessment(assessment)).toBe(false);
  });

  it('should return false when session metadata is empty string', () => {
    const assessment: Assessment = {
      assessment_id: 'test-1',
      assessment_name: 'Test',
      trace_id: 'trace-1',
      metadata: {
        'mlflow.trace.session': '',
      },
    } as any;

    expect(isSessionLevelAssessment(assessment)).toBe(false);
  });

  it('should return false when session metadata is null', () => {
    const assessment: Assessment = {
      assessment_id: 'test-1',
      assessment_name: 'Test',
      trace_id: 'trace-1',
      metadata: {
        'mlflow.trace.session': null,
      },
    } as any;

    expect(isSessionLevelAssessment(assessment)).toBe(false);
  });
});

describe('prettyPrintChatMessage - audio parts', () => {
  it('should extract audio parts and exclude them from content string', () => {
    const message: RawModelTraceChatMessage = {
      role: 'user',
      content: [
        { type: 'text', text: 'Listen to this:' },
        { type: 'input_audio', input_audio: { data: 'base64data', format: 'wav' } },
      ],
    };
    const result = prettyPrintChatMessage(message);
    expect(result?.content).toBe('Listen to this:');
    expect(result?.audioParts).toEqual([{ data: 'base64data', format: 'wav' }]);
  });

  it('should not add audioParts for messages without audio', () => {
    const message: RawModelTraceChatMessage = {
      role: 'user',
      content: [{ type: 'text', text: 'Hello' }],
    };
    const result = prettyPrintChatMessage(message);
    expect(result?.content).toBe('Hello');
    expect(result?.audioParts).toBeUndefined();
  });

  it('should handle multiple audio parts', () => {
    const message: RawModelTraceChatMessage = {
      role: 'user',
      content: [
        { type: 'input_audio', input_audio: { data: 'data1', format: 'wav' } },
        { type: 'text', text: 'and' },
        { type: 'input_audio', input_audio: { data: 'data2', format: 'mp3' } },
      ],
    };
    const result = prettyPrintChatMessage(message);
    expect(result?.content).toBe('and');
    expect(result?.audioParts).toEqual([
      { data: 'data1', format: 'wav' },
      { data: 'data2', format: 'mp3' },
    ]);
  });

  it('should handle string content (no audio parts)', () => {
    const message: RawModelTraceChatMessage = {
      role: 'user',
      content: 'plain string',
    };
    const result = prettyPrintChatMessage(message);
    expect(result?.content).toBe('plain string');
    expect(result?.audioParts).toBeUndefined();
  });

  it('should handle audio-only message (no text content)', () => {
    const message: RawModelTraceChatMessage = {
      role: 'user',
      content: [{ type: 'input_audio', input_audio: { data: 'audiodata', format: 'wav' } }],
    };
    const result = prettyPrintChatMessage(message);
    expect(result?.content).toBe('');
    expect(result?.audioParts).toEqual([{ data: 'audiodata', format: 'wav' }]);
  });
});

describe('createTraceV4SerializedLocation', () => {
  it('should serialize MLFLOW_EXPERIMENT location to experiment ID', () => {
    expect(
      createTraceV4SerializedLocation({
        type: 'MLFLOW_EXPERIMENT',
        mlflow_experiment: { experiment_id: '123' },
      }),
    ).toBe('123');
  });

  it('should serialize UC_SCHEMA location to catalog.schema', () => {
    expect(
      createTraceV4SerializedLocation({
        type: 'UC_SCHEMA',
        uc_schema: { catalog_name: 'catalog', schema_name: 'schema' },
      }),
    ).toBe('catalog.schema');
  });

  it('should serialize UC_TABLE_PREFIX location to catalog.schema.prefix', () => {
    expect(
      createTraceV4SerializedLocation({
        type: 'UC_TABLE_PREFIX',
        uc_table_prefix: { catalog_name: 'catalog', schema_name: 'schema', table_prefix: 'prefix' },
      }),
    ).toBe('catalog.schema.prefix');
  });
});

describe('parseTraceV4SerializedLocation', () => {
  it('should parse 1-part string as MLFLOW_EXPERIMENT', () => {
    expect(parseTraceV4SerializedLocation('123')).toEqual({
      type: 'MLFLOW_EXPERIMENT',
      mlflow_experiment: { experiment_id: '123' },
    });
  });

  it('should parse 2-part string as UC_SCHEMA', () => {
    expect(parseTraceV4SerializedLocation('catalog.schema')).toEqual({
      type: 'UC_SCHEMA',
      uc_schema: { catalog_name: 'catalog', schema_name: 'schema' },
    });
  });

  it('should parse 3-part string as UC_TABLE_PREFIX', () => {
    expect(parseTraceV4SerializedLocation('catalog.schema.prefix')).toEqual({
      type: 'UC_TABLE_PREFIX',
      uc_table_prefix: { catalog_name: 'catalog', schema_name: 'schema', table_prefix: 'prefix' },
    });
  });
});

describe('getRootSpanTimeToFirstTokenMs', () => {
  const makeNode = (attributes: ModelTraceSpanNode['attributes']): ModelTraceSpanNode => ({
    key: 'root',
    title: 'root',
    children: [],
    inputs: undefined,
    outputs: undefined,
    attributes,
    start: 0,
    end: 1,
    type: ModelSpanType.UNKNOWN,
    assessments: [],
    traceId: 'test',
  });

  it('returns null for null rootNode', () => {
    expect(getRootSpanTimeToFirstTokenMs(null)).toBeNull();
  });

  it('returns null when attribute is absent (V3 record)', () => {
    const node = makeNode({ 'some.other.key': 'value' });
    expect(getRootSpanTimeToFirstTokenMs(node)).toBeNull();
  });

  it('returns the numeric value when attribute is a raw number (V3 record)', () => {
    const node = makeNode({ [SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY]: 500 });
    expect(getRootSpanTimeToFirstTokenMs(node)).toBe(500);
  });

  it('returns the numeric value when attribute is a numeric string (V3 record)', () => {
    const node = makeNode({ [SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY]: '500' });
    expect(getRootSpanTimeToFirstTokenMs(node)).toBe(500);
  });

  it('returns 0 (not null) for a zero value — zero is valid', () => {
    const node = makeNode({ [SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY]: 0 });
    expect(getRootSpanTimeToFirstTokenMs(node)).toBe(0);
  });

  it('returns null for non-numeric junk (V3 record)', () => {
    const node = makeNode({ [SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY]: 'abc' });
    expect(getRootSpanTimeToFirstTokenMs(node)).toBeNull();
  });

  it('returns null for an empty or whitespace-only string (not coerced to 0)', () => {
    expect(getRootSpanTimeToFirstTokenMs(makeNode({ [SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY]: '' }))).toBeNull();
    expect(getRootSpanTimeToFirstTokenMs(makeNode({ [SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY]: '   ' }))).toBeNull();
  });

  it('returns null for a boolean attribute value (not coerced to 0/1)', () => {
    expect(getRootSpanTimeToFirstTokenMs(makeNode({ [SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY]: true }))).toBeNull();
    const node = makeNode([{ key: SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY, value: { bool_value: true } }]);
    expect(getRootSpanTimeToFirstTokenMs(node)).toBeNull();
  });

  it('returns numeric value from V4 array-shaped attributes with int_value', () => {
    // V4: attributes is an array of {key, value: {int_value?, string_value?, bool_value?}}
    const node = makeNode([{ key: SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY, value: { int_value: 500 } }]);
    expect(getRootSpanTimeToFirstTokenMs(node)).toBe(500);
  });

  it('returns numeric value from V4 array-shaped attributes with string_value', () => {
    const node = makeNode([{ key: SPAN_ATTRIBUTE_TIME_TO_FIRST_TOKEN_MS_KEY, value: { string_value: '500' } }]);
    expect(getRootSpanTimeToFirstTokenMs(node)).toBe(500);
  });

  it('returns null when V4 array-shaped attributes do not contain the key', () => {
    const node = makeNode([{ key: 'some.other.key', value: { string_value: 'value' } }]);
    expect(getRootSpanTimeToFirstTokenMs(node)).toBeNull();
  });
});

describe('tryDeserializeAttribute', () => {
  it('keeps a large int64-range numeric string as-is instead of losing precision', () => {
    // 2051281657916407550 and 2051281657916407549 differ only in the last digit, well within
    // IEEE-754 double's rounding granularity at this magnitude (~512) — JSON.parse would
    // otherwise silently collapse both to the same corrupted number, 2051281657916407600.
    expect(tryDeserializeAttribute('2051281657916407550')).toBe('2051281657916407550');
    expect(tryDeserializeAttribute('2051281657916407549')).toBe('2051281657916407549');
  });

  it('keeps an unsafe integer whose shortest representation matches its input text', () => {
    // 1000000000000000100 parses to the double 1000000000000000128, but JS prints the shortest
    // text that round-trips ('1000000000000000100'), so a re-stringify check would wrongly
    // accept the corrupted number — only the safe-integer range check catches this.
    expect(tryDeserializeAttribute('1000000000000000100')).toBe('1000000000000000100');
  });
});
