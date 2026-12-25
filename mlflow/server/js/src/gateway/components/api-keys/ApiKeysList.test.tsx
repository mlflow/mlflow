import { describe, jest, beforeEach, test, expect } from '@jest/globals';
import userEvent from '@testing-library/user-event';
import { renderWithDesignSystem, screen, waitFor, within } from '../../../common/utils/TestUtils.react18';
import { ApiKeysList } from './ApiKeysList';
import { useSecretsQuery } from '../../hooks/useSecretsQuery';
import { useEndpointsQuery } from '../../hooks/useEndpointsQuery';
import { useBindingsQuery } from '../../hooks/useBindingsQuery';
import { useModelDefinitionsQuery } from '../../hooks/useModelDefinitionsQuery';
import { useDeleteSecret } from '../../hooks/useDeleteSecret';
import { MemoryRouter } from '../../../common/utils/RoutingUtils';

jest.mock('../../hooks/useSecretsQuery');
jest.mock('../../hooks/useEndpointsQuery');
jest.mock('../../hooks/useBindingsQuery');
jest.mock('../../hooks/useModelDefinitionsQuery');
jest.mock('../../hooks/useDeleteSecret');

const mockSecrets = [
  {
    secret_id: 's-123',
    secret_name: 'openai-key',
    provider: 'openai',
    masked_values: { api_key: 'sk-****1234' },
    created_at: Date.now() / 1000,
    last_updated_at: Date.now() / 1000,
  },
];

const mockEndpoints = [
  {
    endpoint_id: 'ep-123',
    name: 'test-endpoint',
    model_mappings: [
      {
        mapping_id: 'mm-1',
        endpoint_id: 'ep-123',
        model_definition_id: 'md-1',
        model_definition: {
          model_definition_id: 'md-1',
          name: 'test-model',
          secret_id: 's-123',
          secret_name: 'openai-key',
          provider: 'openai',
          model_name: 'gpt-4',
          created_at: Date.now(),
          last_updated_at: Date.now(),
        },
        weight: 1,
        created_at: Date.now(),
      },
    ],
    created_at: Date.now() / 1000,
    last_updated_at: Date.now() / 1000,
  },
];

const mockModelDefinitions = [
  {
    model_definition_id: 'md-1',
    name: 'test-model',
    secret_id: 's-123',
    secret_name: 'openai-key',
    provider: 'openai',
    model_name: 'gpt-4',
    created_at: Date.now() / 1000,
    last_updated_at: Date.now() / 1000,
  },
];

describe('ApiKeysList', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.mocked(useBindingsQuery).mockReturnValue({
      data: [],
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useModelDefinitionsQuery).mockReturnValue({
      data: [],
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useDeleteSecret).mockReturnValue({
      mutateAsync: jest.fn(),
    } as any);
  });

  test('renders error state when API fails', () => {
    jest.mocked(useSecretsQuery).mockReturnValue({
      data: undefined,
      isLoading: false,
      error: new Error('Network error'),
      refetch: jest.fn(),
    } as any);
    jest.mocked(useEndpointsQuery).mockReturnValue({
      data: undefined,
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);

    renderWithDesignSystem(
      <MemoryRouter>
        <ApiKeysList />
      </MemoryRouter>,
    );

    expect(
      screen.getByText('Failed to load API keys. Please check your connection and try again.'),
    ).toBeInTheDocument();
  });

  test('renders loading state', () => {
    jest.mocked(useSecretsQuery).mockReturnValue({
      data: undefined,
      isLoading: true,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useEndpointsQuery).mockReturnValue({
      data: undefined,
      isLoading: true,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useModelDefinitionsQuery).mockReturnValue({
      data: undefined,
      isLoading: true,
      error: undefined,
      refetch: jest.fn(),
    } as any);

    renderWithDesignSystem(
      <MemoryRouter>
        <ApiKeysList />
      </MemoryRouter>,
    );

    expect(screen.getByText('Loading API keys...')).toBeInTheDocument();
  });

  test('renders empty state when no secrets', () => {
    jest.mocked(useSecretsQuery).mockReturnValue({
      data: [],
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useEndpointsQuery).mockReturnValue({
      data: [],
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);

    renderWithDesignSystem(
      <MemoryRouter>
        <ApiKeysList />
      </MemoryRouter>,
    );

    expect(screen.getByText('No API keys created')).toBeInTheDocument();
  });

  test('renders secrets list', () => {
    jest.mocked(useSecretsQuery).mockReturnValue({
      data: mockSecrets,
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useEndpointsQuery).mockReturnValue({
      data: mockEndpoints,
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);

    renderWithDesignSystem(
      <MemoryRouter>
        <ApiKeysList />
      </MemoryRouter>,
    );

    expect(screen.getByText('openai-key')).toBeInTheDocument();
    expect(screen.getByText('OpenAI')).toBeInTheDocument();
  });

  test('filters secrets by search', async () => {
    jest.mocked(useSecretsQuery).mockReturnValue({
      data: [
        ...mockSecrets,
        {
          secret_id: 's-456',
          secret_name: 'anthropic-key',
          provider: 'anthropic',
          masked_values: { api_key: 'sk-****5678' },
          created_at: Date.now() / 1000,
          last_updated_at: Date.now() / 1000,
        },
      ],
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useEndpointsQuery).mockReturnValue({
      data: [],
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);

    renderWithDesignSystem(
      <MemoryRouter>
        <ApiKeysList />
      </MemoryRouter>,
    );

    const searchInput = screen.getByPlaceholderText('Search API Keys');
    await userEvent.type(searchInput, 'anthropic');

    expect(screen.getByText('anthropic-key')).toBeInTheDocument();
    expect(screen.queryByText('openai-key')).not.toBeInTheDocument();
  });

  test('shows model count for secrets', () => {
    jest.mocked(useSecretsQuery).mockReturnValue({
      data: mockSecrets,
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useEndpointsQuery).mockReturnValue({
      data: mockEndpoints,
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useModelDefinitionsQuery).mockReturnValue({
      data: mockModelDefinitions,
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);

    renderWithDesignSystem(
      <MemoryRouter>
        <ApiKeysList />
      </MemoryRouter>,
    );

    expect(screen.getByText('1')).toBeInTheDocument();
  });

  test('calls onKeyClick when secret name is clicked', async () => {
    const onKeyClick = jest.fn();

    jest.mocked(useSecretsQuery).mockReturnValue({
      data: mockSecrets,
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useEndpointsQuery).mockReturnValue({
      data: [],
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);

    renderWithDesignSystem(
      <MemoryRouter>
        <ApiKeysList onKeyClick={onKeyClick} />
      </MemoryRouter>,
    );

    await userEvent.click(screen.getByText('openai-key'));

    expect(onKeyClick).toHaveBeenCalledWith(mockSecrets[0]);
  });

  test('renders delete button disabled when no rows selected', () => {
    jest.mocked(useSecretsQuery).mockReturnValue({
      data: mockSecrets,
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useEndpointsQuery).mockReturnValue({
      data: [],
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);

    renderWithDesignSystem(
      <MemoryRouter>
        <ApiKeysList />
      </MemoryRouter>,
    );

    const deleteButton = screen.getByText('Delete').closest('button');
    expect(deleteButton).toBeDisabled();
  });

  test('enables delete button after selecting a row', async () => {
    jest.mocked(useSecretsQuery).mockReturnValue({
      data: mockSecrets,
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useEndpointsQuery).mockReturnValue({
      data: [],
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);

    renderWithDesignSystem(
      <MemoryRouter>
        <ApiKeysList />
      </MemoryRouter>,
    );

    const checkboxes = screen.getAllByRole('checkbox');
    // First checkbox is select-all, second is the row checkbox
    await userEvent.click(checkboxes[1]);

    expect(screen.getByText('Delete (1)')).toBeInTheDocument();
  });

  test.each([
    { scenario: 'partial failure', failedIds: ['synthetic-key-2'], cancelBeforeRetry: false },
    { scenario: 'total failure', failedIds: ['synthetic-key-1', 'synthetic-key-2'], cancelBeforeRetry: false },
    { scenario: 'cancellation and reopening', failedIds: ['synthetic-key-2'], cancelBeforeRetry: true },
  ])('retries only failed API keys after $scenario', async ({ failedIds, cancelBeforeRetry }) => {
    const secrets = [1, 2].map((number) => ({
      secret_id: `synthetic-key-${number}`,
      secret_name: `Synthetic key ${number}`,
      provider: 'openai',
      masked_values: {},
      created_at: 1700000000000,
      last_updated_at: 1700000000000,
    }));
    jest.mocked(useSecretsQuery).mockReturnValue({
      data: secrets,
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    jest.mocked(useEndpointsQuery).mockReturnValue({
      data: [],
      isLoading: false,
      error: undefined,
      refetch: jest.fn(),
    } as any);
    const deleteSecret = jest.fn<(secretId: string) => Promise<void>>().mockImplementation(async (secretId) => {
      if (failedIds.includes(secretId)) {
        throw new Error('Synthetic deletion failure');
      }
    });
    jest.mocked(useDeleteSecret).mockReturnValue({ mutateAsync: deleteSecret } as any);
    const onApiKeyDeleted = jest.fn();

    renderWithDesignSystem(
      <MemoryRouter>
        <ApiKeysList onApiKeyDeleted={onApiKeyDeleted} />
      </MemoryRouter>,
    );
    await userEvent.click(screen.getAllByRole('checkbox')[1]);
    await userEvent.click(screen.getAllByRole('checkbox')[2]);
    await userEvent.click(screen.getByRole('button', { name: 'Delete (2)' }));
    await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Delete' }));

    const errorText = 'Failed to delete some API keys. Please try again.';
    expect(await screen.findByText(errorText)).toBeVisible();
    expect(screen.getByRole('dialog')).toHaveAccessibleName(
      `Delete ${failedIds.length} API ${failedIds.length === 1 ? 'Key' : 'Keys'}`,
    );
    secrets.forEach((secret, index) => {
      const selected = failedIds.includes(secret.secret_id);
      expect(screen.getAllByRole('checkbox')[index + 1]).toHaveProperty('checked', selected);
      if (selected) {
        expect(within(screen.getByRole('dialog')).getByText(secret.secret_name)).toBeVisible();
      } else {
        expect(within(screen.getByRole('dialog')).queryByText(secret.secret_name)).not.toBeInTheDocument();
      }
    });
    expect(deleteSecret.mock.calls.map(([id]) => id)).toEqual(secrets.map((secret) => secret.secret_id));
    expect(onApiKeyDeleted).toHaveBeenCalledTimes(1);

    if (cancelBeforeRetry) {
      await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Cancel' }));
      await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
      await userEvent.click(screen.getByRole('button', { name: `Delete (${failedIds.length})` }));
      expect(within(screen.getByRole('dialog')).queryByText(errorText)).not.toBeInTheDocument();
      expect(within(screen.getByRole('dialog')).getByText('Synthetic key 2')).toBeVisible();
      expect(within(screen.getByRole('dialog')).queryByText('Synthetic key 1')).not.toBeInTheDocument();
    }

    deleteSecret.mockClear();
    deleteSecret.mockResolvedValue(undefined);
    await userEvent.click(within(screen.getByRole('dialog')).getByRole('button', { name: 'Delete' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(deleteSecret.mock.calls.map(([id]) => id)).toEqual(failedIds);
    expect(screen.getByRole('button', { name: 'Delete' })).toBeDisabled();
    screen.getAllByRole('checkbox').forEach((checkbox) => expect(checkbox).not.toBeChecked());
    expect(onApiKeyDeleted).toHaveBeenCalledTimes(2);
  });
});
