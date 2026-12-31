import { describe, it, expect } from '@jest/globals';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { render } from '@databricks/web-shared/test-utils/render';

import { TokenUsageMetadataItem } from './ModelTraceExplorerRightPaneHeader';

const Wrapper = ({ children }: { children: React.ReactNode }) => (
  <IntlProvider locale="en">
    <DesignSystemProvider>{children}</DesignSystemProvider>
  </IntlProvider>
);

const renderAndOpenBreakdown = async (tokenUsage: Parameters<typeof TokenUsageMetadataItem>[0]['tokenUsage']) => {
  render(<TokenUsageMetadataItem tokenUsage={tokenUsage} />, { wrapper: Wrapper });
  await userEvent.hover(screen.getByText(/ tokens$/));
  await screen.findByText('Usage breakdown');
};

describe('TokenUsageMetadataItem', () => {
  it('shows reasoning and modality rows when the usage carries them', async () => {
    await renderAndOpenBreakdown({
      input_tokens: 100,
      output_tokens: 50,
      total_tokens: 150,
      text_input_tokens: 60,
      image_input_tokens: 40,
      audio_input_tokens: 0,
      reasoning_output_tokens: 30,
      text_output_tokens: 20,
      image_output_tokens: 0,
      audio_output_tokens: 0,
    });

    expect(screen.getByText('Text input')).toBeInTheDocument();
    expect(screen.getByText('Image input')).toBeInTheDocument();
    expect(screen.getByText('Audio input')).toBeInTheDocument();
    expect(screen.getByText('Reasoning tokens')).toBeInTheDocument();
    expect(screen.getByText('Text output')).toBeInTheDocument();
    expect(screen.getByText('Image output')).toBeInTheDocument();
    expect(screen.getByText('Audio output')).toBeInTheDocument();
  });

  it('hides reasoning and modality rows when the usage does not carry them', async () => {
    await renderAndOpenBreakdown({ input_tokens: 100, output_tokens: 50, total_tokens: 150 });

    expect(screen.getByText('Input tokens')).toBeInTheDocument();
    expect(screen.getByText('Output tokens')).toBeInTheDocument();
    expect(screen.queryByText('Text input')).not.toBeInTheDocument();
    expect(screen.queryByText('Reasoning tokens')).not.toBeInTheDocument();
    expect(screen.queryByText('Text output')).not.toBeInTheDocument();
  });
});
