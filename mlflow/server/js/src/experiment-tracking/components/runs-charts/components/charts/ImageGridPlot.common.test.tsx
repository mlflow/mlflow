import type { PropsWithChildren } from 'react';
import { IntlProvider } from 'react-intl';
import { DesignSystemProvider } from '@databricks/design-system';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, jest } from '@jest/globals';
import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { getArtifactBlob } from '@mlflow/mlflow/src/common/utils/ArtifactUtils';
import Utils from '@mlflow/mlflow/src/common/utils/Utils';
import {
  fetchArtifactPreferPresigned,
  fetchRunArtifactPreferPresigned,
} from '@mlflow/mlflow/src/experiment-tracking/utils/PresignedArtifactUtils';
import { ArtifactImagePlot, ImageGridRunHeader, RunArtifactImagePlot } from './ImageGridPlot.common';

const TestProviders = ({ children }: PropsWithChildren<unknown>) => (
  <IntlProvider locale="en">
    <DesignSystemProvider>{children}</DesignSystemProvider>
  </IntlProvider>
);

jest.mock('@mlflow/mlflow/src/experiment-tracking/utils/PresignedArtifactUtils', () => ({
  fetchArtifactPreferPresigned: jest.fn(),
  fetchRunArtifactPreferPresigned: jest.fn(),
}));

const renderHeader = ({ showParams }: { showParams?: boolean } = {}) => {
  return render(
    <TestProviders>
      <ImageGridRunHeader
        displayName="training-run"
        params={{
          lr: { key: 'lr', value: 0.1 },
          batchSize: { key: 'batch_size', value: 4 },
        }}
        showParams={showParams}
      />
    </TestProviders>,
  );
};

describe('ImageGridRunHeader', () => {
  it('shows run params by default', () => {
    renderHeader();

    expect(screen.getByText('lr=0.1, batch_size=4')).toBeInTheDocument();
  });

  it('hides run params when disabled', () => {
    renderHeader({ showParams: false });

    expect(screen.getByText('training-run')).toBeInTheDocument();
    expect(screen.queryByText('lr=0.1, batch_size=4')).not.toBeInTheDocument();
  });
});

describe('RunArtifactImagePlot', () => {
  const originalImageSrc = Object.getOwnPropertyDescriptor(window.Image.prototype, 'src');
  beforeAll(() => {
    Object.defineProperty(window.Image.prototype, 'src', {
      configurable: true,
      set() {
        Promise.resolve().then(() => this.onload?.());
      },
      get() {
        return '';
      },
    });
  });
  afterAll(() => {
    Object.defineProperty(window.Image.prototype, 'src', originalImageSrc!);
  });
  beforeEach(() => {
    jest.mocked(fetchArtifactPreferPresigned).mockResolvedValue(new Blob(['image']));
    jest.mocked(fetchRunArtifactPreferPresigned).mockResolvedValue(new Blob(['image']));
    Object.defineProperty(URL, 'createObjectURL', {
      configurable: true,
      value: jest.fn().mockReturnValueOnce('blob:compressed').mockReturnValueOnce('blob:full'),
    });
    Object.defineProperty(URL, 'revokeObjectURL', { configurable: true, value: jest.fn() });
  });
  afterEach(() => {
    jest.clearAllMocks();
  });

  it.each([undefined, 's3://bucket/run-123/artifacts'])(
    'fetches only the thumbnail until the preview opens (root: %s)',
    async (artifactRootUri) => {
      const { container, unmount } = render(
        <TestProviders>
          <RunArtifactImagePlot
            runUuid="run-123"
            filepath="images/full.png"
            compressedFilepath="images/thumbnail.png"
            artifactRootUri={artifactRootUri}
          />
        </TestProviders>,
      );
      const fetchImage = artifactRootUri ? fetchArtifactPreferPresigned : fetchRunArtifactPreferPresigned;
      await waitFor(() => expect(container.querySelector('img')).toHaveAttribute('src', 'blob:compressed'));
      expect(fetchImage).toHaveBeenCalledTimes(1);
      if (artifactRootUri) {
        expect(fetchArtifactPreferPresigned).toHaveBeenCalledWith(
          { runUuid: 'run-123', path: 'images/thumbnail.png', artifactRootUri },
          expect.stringContaining('path=images%2Fthumbnail.png'),
          getArtifactBlob,
        );
        expect(fetchRunArtifactPreferPresigned).not.toHaveBeenCalled();
      } else {
        expect(fetchRunArtifactPreferPresigned).toHaveBeenCalledWith(
          'run-123',
          'images/thumbnail.png',
          expect.stringContaining('path=images%2Fthumbnail.png'),
          getArtifactBlob,
        );
      }
      await userEvent.click(container.querySelector('img')!);
      await waitFor(() => expect(fetchImage).toHaveBeenCalledTimes(2));
      expect(URL.createObjectURL).toHaveBeenCalledTimes(2);
      unmount();
      expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:compressed');
      expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:full');
    },
  );

  it('does not allocate a blob URL when a pending thumbnail completes after unmount', async () => {
    let resolve: (blob: Blob) => void = () => {};
    jest.mocked(fetchRunArtifactPreferPresigned).mockReturnValueOnce(
      new Promise<Blob>((r) => {
        resolve = r;
      }),
    );
    const { unmount } = render(
      <TestProviders>
        <RunArtifactImagePlot runUuid="run" filepath="full.png" compressedFilepath="thumb.png" />
      </TestProviders>,
    );
    unmount();
    await act(async () => resolve(new Blob(['thumbnail'])));
    expect(URL.createObjectURL).not.toHaveBeenCalled();
  });

  it('reserves the image dimensions while the thumbnail is loading', () => {
    jest.mocked(fetchRunArtifactPreferPresigned).mockReturnValueOnce(new Promise(() => {}));
    const { container } = render(
      <TestProviders>
        <RunArtifactImagePlot
          runUuid="run"
          filepath="full.png"
          compressedFilepath="thumb.png"
          imageSize={200}
          maxImageSize={250}
        />
      </TestProviders>,
    );
    expect(container.querySelector('[aria-busy="true"]')).toHaveStyle({
      width: '200px',
      height: '200px',
      maxWidth: '250px',
      maxHeight: '250px',
    });
    expect(fetchRunArtifactPreferPresigned).toHaveBeenCalledTimes(1);
  });

  it('shows missing thumbnails within each sized cell without sending global notifications', async () => {
    const notify = jest.spyOn(Utils, 'logErrorAndNotifyUser');
    jest.mocked(fetchRunArtifactPreferPresigned).mockRejectedValue(new Error('Image not found'));
    const { container } = render(
      <TestProviders>
        <RunArtifactImagePlot runUuid="run-1" filepath="full.png" compressedFilepath="thumb.png" imageSize={200} />
        <RunArtifactImagePlot runUuid="run-2" filepath="full.png" compressedFilepath="thumb.png" imageSize={200} />
      </TestProviders>,
    );
    expect(await screen.findAllByText('Image unavailable')).toHaveLength(2);
    for (const frame of container.querySelectorAll('[aria-busy="false"]')) {
      expect(frame).toHaveStyle({ width: '200px', height: '200px' });
    }
    expect(fetchRunArtifactPreferPresigned).toHaveBeenCalledTimes(2);
    expect(URL.createObjectURL).not.toHaveBeenCalled();
    expect(notify).not.toHaveBeenCalled();
    notify.mockRestore();
  });

  it('keeps the thumbnail and shows a local error when its original is missing', async () => {
    const notify = jest.spyOn(Utils, 'logErrorAndNotifyUser');
    jest
      .mocked(fetchRunArtifactPreferPresigned)
      .mockResolvedValueOnce(new Blob(['thumbnail']))
      .mockRejectedValueOnce(new Error('Original not found'));
    const { container, unmount } = render(
      <TestProviders>
        <RunArtifactImagePlot runUuid="run" filepath="full.png" compressedFilepath="thumb.png" imageSize={200} />
      </TestProviders>,
    );
    await waitFor(() => expect(container.querySelector('img')).toHaveAttribute('src', 'blob:compressed'));
    expect(fetchRunArtifactPreferPresigned).toHaveBeenCalledTimes(1);
    await userEvent.click(container.querySelector('img')!);
    expect(await screen.findByText('Full-size image unavailable')).toBeInTheDocument();
    expect(container.querySelector('img')).toHaveAttribute('src', 'blob:compressed');
    expect(container.querySelector('[aria-busy="false"]')).toHaveStyle({ width: '200px', height: '200px' });
    expect(fetchRunArtifactPreferPresigned).toHaveBeenCalledTimes(2);
    expect(URL.createObjectURL).toHaveBeenCalledTimes(1);
    expect(notify).not.toHaveBeenCalled();
    unmount();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:compressed');
    notify.mockRestore();
  });

  it('does not allocate a blob URL when a pending original completes after unmount', async () => {
    let resolve: (blob: Blob) => void = () => {};
    jest
      .mocked(fetchRunArtifactPreferPresigned)
      .mockResolvedValueOnce(new Blob(['thumbnail']))
      .mockReturnValueOnce(
        new Promise<Blob>((r) => {
          resolve = r;
        }),
      );
    const { container, unmount } = render(
      <TestProviders>
        <RunArtifactImagePlot runUuid="run" filepath="full.png" compressedFilepath="thumb.png" />
      </TestProviders>,
    );
    await waitFor(() => expect(container.querySelector('img')).toHaveAttribute('src', 'blob:compressed'));
    await userEvent.click(container.querySelector('img')!);
    expect(fetchRunArtifactPreferPresigned).toHaveBeenCalledTimes(2);
    unmount();
    await act(async () => resolve(new Blob(['original'])));
    expect(URL.createObjectURL).toHaveBeenCalledTimes(1);
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:compressed');
  });

  it('renders an SVG thumbnail and original from data: URLs, not blob URLs', async () => {
    const type = 'image/svg+xml; charset=utf-8';
    jest
      .mocked(fetchRunArtifactPreferPresigned)
      .mockResolvedValueOnce(new Blob(['<svg id="thumb"/>'], { type }))
      .mockResolvedValueOnce(new Blob(['<svg id="full"/>'], { type }));
    const { container } = render(
      <TestProviders>
        <RunArtifactImagePlot runUuid="run" filepath="full.svg" compressedFilepath="thumb.svg" />
      </TestProviders>,
    );
    const thumbnailUrl = `data:image/svg+xml;base64,${btoa('<svg id="thumb"/>')}`;
    await waitFor(() => expect(container.querySelector('img')).toHaveAttribute('src', thumbnailUrl));
    await userEvent.click(container.querySelector('img')!);
    const originalUrl = `data:image/svg+xml;base64,${btoa('<svg id="full"/>')}`;
    await waitFor(() => expect(document.querySelector(`img[src='${originalUrl}']`)).toBeInTheDocument());
    expect(URL.createObjectURL).not.toHaveBeenCalled();
  });

  it.each([
    ['image/png', 'image/png'],
    ['image/webp', 'image/webp'],
    ['text/html; charset=utf-8', 'application/octet-stream'],
    ['', 'application/octet-stream'],
  ])('renders a non-SVG image served as "%s" from a blob URL typed "%s"', async (contentType, blobType) => {
    jest.mocked(fetchRunArtifactPreferPresigned).mockResolvedValue(new Blob(['image'], { type: contentType }));
    const { container } = render(
      <TestProviders>
        <RunArtifactImagePlot runUuid="run" filepath="full.png" compressedFilepath="thumb.png" />
      </TestProviders>,
    );
    await waitFor(() => expect(container.querySelector('img')).toHaveAttribute('src', 'blob:compressed'));
    await userEvent.click(container.querySelector('img')!);
    await waitFor(() => expect(URL.createObjectURL).toHaveBeenCalledTimes(2));
    expect(jest.mocked(URL.createObjectURL).mock.calls.map(([blob]) => (blob as Blob).type)).toEqual([
      blobType,
      blobType,
    ]);
  });

  it('ignores a stale SVG read after the path changes', async () => {
    const readAsDataURL = FileReader.prototype.readAsDataURL;
    let finishFirstRead: () => Promise<unknown> = () => Promise.resolve();
    // Hold the first read until `finishFirstRead` is called; later reads run normally.
    const readSpy = jest.spyOn(FileReader.prototype, 'readAsDataURL').mockImplementationOnce(function (
      this: FileReader,
      blob: Blob,
    ) {
      finishFirstRead = () =>
        new Promise((resolve) => {
          this.addEventListener('loadend', resolve);
          readAsDataURL.call(this, blob);
        });
    });
    const fetchImage = (path: string) => Promise.resolve(new Blob([`<svg id="${path}"/>`], { type: 'image/svg+xml' }));
    const renderPlot = (path: string) => (
      <TestProviders>
        <ArtifactImagePlot filepath={path} compressedFilepath={path} fetchImage={fetchImage} />
      </TestProviders>
    );
    const { container, rerender } = render(renderPlot('first.svg'));
    await waitFor(() => expect(readSpy).toHaveBeenCalledTimes(1));
    rerender(renderPlot('second.svg'));
    const secondUrl = `data:image/svg+xml;base64,${btoa('<svg id="second.svg"/>')}`;
    await waitFor(() => expect(container.querySelector('img')).toHaveAttribute('src', secondUrl));

    await act(async () => {
      await finishFirstRead();
    });
    expect(container.querySelector('img')).toHaveAttribute('src', secondUrl);
    readSpy.mockRestore();
  });
});
