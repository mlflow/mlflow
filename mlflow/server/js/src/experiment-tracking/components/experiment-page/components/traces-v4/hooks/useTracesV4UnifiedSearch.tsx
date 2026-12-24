import { useCallback, useMemo, useState, type RefObject } from 'react';
import type { InputRef } from '@databricks/design-system';
import type { ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
import { FilterOp, type FilterClause, type TraceFilterModel } from '@databricks/web-shared/traces-table';
import { TracesV4DraftSearch, TracesV4Search, type TracesV4SearchProps } from '../components/TracesV4Search';
import type { TracesV4ToolbarSlots } from '../components/TracesV4Toolbar';
import type { UseDebouncedSearchInputResult } from './useDebouncedSearchInput';
import type { UseTracesV4SearchDraftResult } from './useTracesV4SearchDraft';

interface UseTracesV4UnifiedSearchParams {
  filterModel: TraceFilterModel;
  setFilterModel: (next: TraceFilterModel) => void;
  tagFilters: { key: string; value: string }[];
  setTagFilters: (filters: { key: string; value: string }[]) => void;
  searchInput: UseTracesV4SearchDraftResult | UseDebouncedSearchInputResult;
  enableAiFilter?: boolean;
}

interface RenderSearchControlParams {
  renderFilterEditor: TracesV4ToolbarSlots['renderFilterEditor'];
  traces: ModelTraceInfoV3[];
  filterFields?: TracesV4SearchProps['filterFields'];
  inputRef: RefObject<InputRef>;
  /** Resets the in-memory recent searches when it changes (e.g. another experiment or run). */
  resetKey: string;
  isSearchPending: boolean;
}

const isSameClause = (left: FilterClause, right: FilterClause) =>
  left.field === right.field &&
  left.key === right.key &&
  left.operator === right.operator &&
  left.value === right.value &&
  left.values?.length === right.values?.length &&
  (left.values?.every((value, index) => value === right.values?.[index]) ?? true);

/**
 * State for the unified traces search, which shows the applied filters as pills inside the search box
 * and turns typed `field operator value` queries into filter clauses.
 */
export const useTracesV4UnifiedSearch = ({
  filterModel,
  setFilterModel,
  tagFilters,
  setTagFilters,
  searchInput,
  enableAiFilter,
}: UseTracesV4UnifiedSearchParams) => {
  const [searchMinimumWidth, setSearchMinimumWidth] = useState(340);

  // Click-to-filter tags live in the URL and show as pills too. They stay in the URL until their own
  // pill is edited or removed, so a reload, a shared link or Back keeps them.
  const searchFilterModel = useMemo(
    () => [
      ...filterModel,
      ...tagFilters.map(({ key, value }) => ({ field: 'tag', key, operator: FilterOp.EQUALS, value })),
    ],
    [filterModel, tagFilters],
  );

  const setSearchFilters = useCallback(
    (next: TraceFilterModel) => {
      const isUrlTagClause = (clause: FilterClause) =>
        clause.field === 'tag' &&
        clause.operator === FilterOp.EQUALS &&
        tagFilters.some(({ key, value }) => key === clause.key && value === clause.value);
      const keptTagFilters = tagFilters.filter(({ key, value }) =>
        next.some((clause) => isUrlTagClause(clause) && clause.key === key && clause.value === value),
      );
      setFilterModel(next.filter((clause) => !isUrlTagClause(clause)));
      if (keptTagFilters.length !== tagFilters.length) {
        setTagFilters(keptTagFilters);
      }
    },
    [setFilterModel, tagFilters, setTagFilters],
  );

  // Picking a filter replaces the typed query that produced it.
  const addSearchFilter = useCallback(
    (clause: FilterClause) => {
      if (!searchFilterModel.some((existing) => isSameClause(existing, clause))) {
        setFilterModel([...filterModel, clause]);
      }
      searchInput.clear();
    },
    [filterModel, searchFilterModel, setFilterModel, searchInput],
  );

  const addAiFilters = (clauses: FilterClause[]) => {
    const next = [...searchFilterModel];
    for (const clause of clauses) {
      if (!next.some((existing) => isSameClause(existing, clause))) next.push(clause);
    }
    setSearchFilters(next);
  };

  const runTextSearch = useCallback(
    (text: string) => {
      searchInput.setInput(text);
      searchInput.submit();
    },
    [searchInput],
  );

  const renderSearchControl = ({
    renderFilterEditor,
    traces,
    filterFields,
    inputRef,
    resetKey,
    isSearchPending,
  }: RenderSearchControlParams) => {
    const commonProps = {
      traces,
      filterFields,
      onChange: searchInput.setInput,
      onClear: searchInput.clear,
      onSubmit: searchInput.submit,
      filterModel: searchFilterModel,
      onRemoveFilter: (index: number) => setSearchFilters(searchFilterModel.filter((_, i) => i !== index)),
      onRunTextSearch: runTextSearch,
      onApplyFilter: addSearchFilter,
      onApplyAiFilters: enableAiFilter ? addAiFilters : undefined,
      onMinimumWidthChange: setSearchMinimumWidth,
      inputRef,
      isSearchPending,
    };
    return renderFilterEditor((openEditor) =>
      'draft' in searchInput ? (
        <TracesV4DraftSearch {...commonProps} key={resetKey} draft={searchInput.draft} onOpenFilter={openEditor} />
      ) : (
        <TracesV4Search {...commonProps} key={resetKey} value={searchInput.input} onOpenFilter={openEditor} />
      ),
    );
  };

  return { searchFilterModel, setSearchFilters, searchMinimumWidth, renderSearchControl };
};
