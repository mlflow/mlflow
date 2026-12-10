import { describe, expect, it } from '@jest/globals';
import { fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { QueryClient, QueryClientProvider } from '../../../common/utils/reactQueryHooks';
import { renderWithDesignSystem, screen } from '../../../common/utils/TestUtils.react18';
import type { TrafficSplitModel } from '../../hooks/useEditEndpointForm';
import { TrafficSplitConfigurator } from './TrafficSplitConfigurator';

const makeModel = (clientId: string, weight: number): TrafficSplitModel => ({
  clientId,
  modelDefinitionName: '',
  provider: '',
  modelName: '',
  secretMode: 'new',
  existingSecretId: '',
  newSecret: { name: '', authMode: '', secretFields: {}, configFields: {} },
  weight,
});

function StatefulConfigurator({ initialModels }: { initialModels: TrafficSplitModel[] }) {
  const [models, setModels] = useState(initialModels);
  return (
    <>
      <TrafficSplitConfigurator value={models} onChange={setModels} />
      <button onClick={() => setModels(initialModels)}>Reset weights</button>
    </>
  );
}

function renderConfigurator(models: TrafficSplitModel[]) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false, staleTime: Infinity, cacheTime: 0 } },
  });
  // Keep provider discovery local while exercising the real row and input state.
  queryClient.setQueryData(['gateway_providers'], { providers: [] });
  queryClient.setQueryData(['gateway_secrets', {}], { secrets: [] });
  return renderWithDesignSystem(
    <QueryClientProvider client={queryClient}>
      <StatefulConfigurator initialModels={models} />
    </QueryClientProvider>,
  );
}

const weights = () => screen.getAllByRole('spinbutton', { name: 'Weight' }) as HTMLInputElement[];

describe('TrafficSplitConfigurator row state', () => {
  it.each([0, 1, 2])('keeps the remaining weights when edited row %s is removed', async (removedIndex) => {
    const models = [makeModel('first', 50), makeModel('middle', 30), makeModel('last', 20)];
    const { container } = renderConfigurator(models);
    fireEvent.change(weights()[removedIndex], { target: { value: '15' } });

    const removeButtons = container.querySelectorAll<HTMLButtonElement>(
      'button[data-component-id="mlflow.gateway.traffic-split.remove"]',
    );
    await userEvent.click(removeButtons[removedIndex]);

    const remaining = models.filter((_, index) => index !== removedIndex);
    expect(weights().map((input) => input.value)).toEqual(remaining.map((model) => String(model.weight)));
    expect(
      screen.getByText(new RegExp(`Total:.*${remaining.reduce((sum, model) => sum + model.weight, 0)}%`)),
    ).toBeInTheDocument();
  });

  it("keeps a surviving row's draft text when another row is removed", async () => {
    const { container } = renderConfigurator([makeModel('first', 50), makeModel('last', 50)]);
    fireEvent.change(weights()[1], { target: { value: '025' } });
    expect(weights()[1].value).toBe('025');

    await userEvent.click(
      container.querySelector<HTMLButtonElement>('button[data-component-id="mlflow.gateway.traffic-split.remove"]')!,
    );

    expect(weights()[0].value).toBe('025');
    expect(screen.getByText(/Total:.*25%/)).toBeInTheDocument();
  });

  it('shows the reset weight instead of the previous edit', async () => {
    renderConfigurator([makeModel('first', 100)]);
    fireEvent.change(weights()[0], { target: { value: '75' } });
    expect(weights()[0]).toHaveValue(75);

    await userEvent.click(screen.getByRole('button', { name: 'Reset weights' }));

    expect(weights()[0]).toHaveValue(100);
    expect(screen.getByText(/Total:.*100%/)).toBeInTheDocument();
  });

  it('preserves typed zero and an empty draft', () => {
    renderConfigurator([makeModel('first', 100)]);

    fireEvent.change(weights()[0], { target: { value: '0' } });
    expect(weights()[0].value).toBe('0');
    expect(screen.getByText(/Total:.*0%/)).toBeInTheDocument();

    fireEvent.change(weights()[0], { target: { value: '' } });
    expect(weights()[0].value).toBe('');
    expect(screen.getByText(/Total:.*0%/)).toBeInTheDocument();
  });

  it('keeps new blank rows independent before they have backend IDs', async () => {
    const { container } = renderConfigurator([]);
    await userEvent.click(screen.getByRole('button', { name: 'Add model' }));
    await userEvent.click(screen.getByRole('button', { name: 'Add model' }));
    fireEvent.change(weights()[0], { target: { value: '60' } });

    await userEvent.click(
      container.querySelector<HTMLButtonElement>('button[data-component-id="mlflow.gateway.traffic-split.remove"]')!,
    );

    expect(weights()).toHaveLength(1);
    expect(weights()[0].value).toBe('');
    expect(screen.getByText(/Total:.*0%/)).toBeInTheDocument();
  });
});
