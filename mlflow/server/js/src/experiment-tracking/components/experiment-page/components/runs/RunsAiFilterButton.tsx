import { AiFilterButton } from '../../../AiFilterButton';

// Recognizes the expression syntax in RunsSearchTooltipContent, including singular key aliases.
export const isSearchRunsExpression = (value: string) =>
  /^(?:attributes?|metrics?|params?|tags?|datasets?)\./i.test(value) &&
  /\s(?:=|!=|>=|<=|>|<|(?:NOT\s+)?(?:LIKE|ILIKE|RLIKE|IN)|IS\s+(?:NOT\s+)?NULL)(?:\s|$|\()/i.test(value);

export const RunsAiFilterButton = ({ onApply }: { onApply: (filter: string) => void }) => (
  <AiFilterButton
    instructions={
      `Include all constraints. For "failed runs with accuracy of at least 0.9", return ["attributes.status = 'FAILED'", "metrics.accuracy >= 0.9"]. ` +
      "Use MLflow SearchRuns syntax. Examples: attributes.status = 'FAILED', attributes.run_name ILIKE '%baseline%', " +
      "metrics.accuracy >= 0.9, params.model = 'tree', tags.team = 'research'. " +
      `For dates, now is ${new Date().toISOString()}; use attributes.start_time in Unix milliseconds. ` +
      'Use one comparison per array element. Do not use OR, SELECT, or SQL statements.'
    }
    parseFilter={(parts) => {
      if (!parts.every(isSearchRunsExpression)) return undefined;
      const expression = parts.join(' AND ');
      return { filter: expression, expression };
    }}
    onApply={onApply}
  />
);
