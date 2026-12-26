/**
 * NOTE: this code file was automatically migrated to TypeScript using ts-migrate and
 * may contain multiple `any` type annotations and `@ts-expect-error` directives.
 * If possible, please improve types while making changes to this file. If the type
 * annotations are already looking good, please remove this comment.
 */

import { describe, beforeAll, jest, afterAll, beforeEach, test, expect } from '@jest/globals';
import React from 'react';
import { shallow } from 'enzyme';
import { waitFor } from '@testing-library/react';
import ShowArtifactImageView from './ShowArtifactImageView';
import { ArtifactPreviewTooLargeError } from '../../../common/utils/ArtifactUtils';
import { mountWithIntl } from '../../../common/utils/TestUtils.enzyme';
import { ArtifactViewErrorState } from './ArtifactViewErrorState';
import { ArtifactViewSkeleton } from './ArtifactViewSkeleton';

describe('ShowArtifactImageView', () => {
  let wrapper: any;
  let minimalProps: any;
  let objectUrlSpy: any;

  beforeAll(() => {
    objectUrlSpy = jest.spyOn(window.URL, 'createObjectURL').mockImplementation(() => 'blob:abc-12345');
  });

  afterAll(() => {
    objectUrlSpy.mockRestore();
  });

  beforeEach(() => {
    minimalProps = {
      path: 'fakePath',
      runUuid: 'fakeUuid',
      artifactRootUri: 'mlflow-artifacts:/1/fakeUuid/artifacts',
    };
  });

  test('should render with minimal props without exploding', () => {
    wrapper = shallow(<ShowArtifactImageView {...minimalProps} />);
    expect(wrapper.length).toBe(1);
  });

  test('should fetch image as an XHR', async () => {
    const getArtifact = jest.fn(() => Promise.resolve(new ArrayBuffer(8)));
    wrapper = mountWithIntl(<ShowArtifactImageView {...minimalProps} getArtifact={getArtifact} />);
    await new Promise(setImmediate);
    // @ts-expect-error Expected 0 arguments, but got 1
    expect(getArtifact).toHaveBeenCalledWith('ajax-api/2.0/mlflow-artifacts/artifacts/1/fakeUuid/artifacts/fakePath');
    wrapper.update();
    expect(wrapper.find('img[src="blob:abc-12345"]').length).toBeTruthy();
  });

  test.each(['chart.svg', 'CHART.SVG'])('renders %s from a data: URL, not a blob URL', async (path) => {
    objectUrlSpy.mockClear();
    const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="1" height="1"/>';
    const getArtifact = jest.fn(() => Promise.resolve(new TextEncoder().encode(svg).buffer));
    wrapper = mountWithIntl(<ShowArtifactImageView {...minimalProps} path={path} getArtifact={getArtifact} />);
    await waitFor(() => {
      wrapper.update();
      expect(wrapper.find('img').length).toBeTruthy();
    });
    expect(objectUrlSpy).not.toHaveBeenCalled();
    const src = wrapper.find('img').first().prop('src');
    expect(src.startsWith('data:image/svg+xml;base64,')).toBe(true);
    expect(atob(src.split(',')[1])).toBe(svg);
  });

  test('renders a non-SVG image from an untyped blob URL', async () => {
    let blobType: string | undefined;
    objectUrlSpy.mockImplementation((blob: Blob) => {
      blobType = blob.type;
      return 'blob:png';
    });
    const getArtifact = jest.fn(() => Promise.resolve(new ArrayBuffer(8)));
    wrapper = mountWithIntl(<ShowArtifactImageView {...minimalProps} path="plot.png" getArtifact={getArtifact} />);
    await new Promise(setImmediate);
    wrapper.update();
    expect(wrapper.find('img').first().prop('src')).toBe('blob:png');
    expect(blobType).toBe('');
  });

  test('should ignore a stale response after the path changes', async () => {
    let resolveFirst: (value: ArrayBuffer) => void = () => {};
    const firstBytes = new ArrayBuffer(1);
    const secondBytes = new ArrayBuffer(2);
    const getArtifact = jest.fn((url: string) =>
      url.includes('first.png')
        ? new Promise<ArrayBuffer>((resolve) => {
            resolveFirst = resolve;
          })
        : Promise.resolve(secondBytes),
    );
    objectUrlSpy.mockImplementation((blob: Blob) => (blob.size === 1 ? 'blob:first' : 'blob:second'));

    wrapper = mountWithIntl(<ShowArtifactImageView {...minimalProps} path="first.png" getArtifact={getArtifact} />);
    wrapper.setProps({ path: 'second.png' });
    await new Promise((resolve) => setImmediate(resolve));
    wrapper.update();
    expect(wrapper.find('img').first().prop('src')).toBe('blob:second');

    resolveFirst(firstBytes);
    await new Promise((resolve) => setImmediate(resolve));
    wrapper.update();
    expect(wrapper.find('img').first().prop('src')).toBe('blob:second');
    expect(wrapper.find('img').first().prop('alt')).toBe('second.png');
  });

  test('should ignore a stale SVG read after the path changes', async () => {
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
    const getArtifact = jest.fn((url: string) =>
      Promise.resolve(new TextEncoder().encode(url.includes('first.svg') ? '<svg id="1"/>' : '<svg id="2"/>').buffer),
    );
    const secondUrl = `data:image/svg+xml;base64,${btoa('<svg id="2"/>')}`;

    wrapper = mountWithIntl(<ShowArtifactImageView {...minimalProps} path="first.svg" getArtifact={getArtifact} />);
    await waitFor(() => expect(readSpy).toHaveBeenCalledTimes(1));
    wrapper.setProps({ path: 'second.svg' });
    await waitFor(() => {
      wrapper.update();
      expect(wrapper.find('img').first().prop('src')).toBe(secondUrl);
    });

    await finishFirstRead();
    await new Promise((resolve) => setImmediate(resolve));
    wrapper.update();
    expect(wrapper.find('img').first().prop('src')).toBe(secondUrl);
    readSpy.mockRestore();
  });

  test('shows a loading placeholder and a local error for an oversized image', async () => {
    const getArtifact = jest.fn<() => Promise<ArrayBuffer>>().mockRejectedValue(new ArtifactPreviewTooLargeError());
    wrapper = mountWithIntl(<ShowArtifactImageView {...minimalProps} getArtifact={getArtifact} />);
    expect(wrapper.find(ArtifactViewSkeleton)).toHaveLength(1);
    await new Promise(setImmediate);
    wrapper.update();
    expect(getArtifact).toHaveBeenCalledTimes(1);
    expect(wrapper.find(ArtifactViewSkeleton)).toHaveLength(0);
    expect(wrapper.find(ArtifactViewErrorState)).toHaveLength(1);
    expect(wrapper.find('img[src="blob:abc-12345"]')).toHaveLength(0);
  });
});
