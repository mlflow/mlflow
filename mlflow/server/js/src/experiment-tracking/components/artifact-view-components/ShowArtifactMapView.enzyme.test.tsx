/**
 * NOTE: this code file was automatically migrated to TypeScript using ts-migrate and
 * may contain multiple `any` type annotations and `@ts-expect-error` directives.
 * If possible, please improve types while making changes to this file. If the type
 * annotations are already looking good, please remove this comment.
 */

import { describe, beforeEach, jest, test, expect } from '@jest/globals';
import React from 'react';
import { shallow, mount } from 'enzyme';
import ShowArtifactMapView, { getFeatureStyle } from './ShowArtifactMapView';
import { mountWithIntl } from '../../../common/utils/TestUtils.enzyme';

// jsdom does not implement SVG geometry, so Leaflet would find no renderer for vector layers.
jest.mock('leaflet', () => {
  (globalThis as any).SVGSVGElement.prototype.createSVGRect = () => ({});
  return jest.requireActual<typeof import('leaflet')>('leaflet');
});

describe('ShowArtifactMapView', () => {
  let wrapper: any;
  let instance;
  let minimalProps: any;
  let commonProps;

  beforeEach(() => {
    minimalProps = {
      path: 'fakepath',
      runUuid: 'fakeUuid',
    };
    // Mock the `getArtifact` function to avoid spurious network errors
    // during testing
    const getArtifact = jest.fn((artifactLocation) => {
      return Promise.resolve('some content');
    });
    commonProps = { ...minimalProps, getArtifact: getArtifact };
    wrapper = shallow(<ShowArtifactMapView {...commonProps} />);
  });

  test('should render with minimal props without exploding', () => {
    wrapper = shallow(<ShowArtifactMapView {...minimalProps} />);
    expect(wrapper.length).toBe(1);
  });

  // eslint-disable-next-line jest/no-done-callback -- TODO(FEINF-1337)
  test('should render error message when error occurs', (done) => {
    const getArtifact = jest.fn((artifactLocation) => {
      return Promise.reject(new Error('my error text'));
    });
    const props = { ...minimalProps, getArtifact: getArtifact };
    wrapper = shallow(<ShowArtifactMapView {...props} />);
    setImmediate(() => {
      expect(wrapper.find('.artifact-map-view-error').length).toBe(1);
      expect(wrapper.instance().state.loading).toBe(false);
      expect(wrapper.instance().state.html).toBeUndefined();
      expect(wrapper.instance().state.error).toBeDefined();
      done();
    });
  });

  test('should render loading text when view is loading', () => {
    instance = wrapper.instance();
    instance.setState({ loading: true });
    expect(wrapper.find('.artifact-map-view-loading').length).toBe(1);
  });

  // eslint-disable-next-line jest/no-done-callback -- TODO(FEINF-1337)
  test('should render simple geoJSON in map view', (done) => {
    const getArtifact = jest.fn((artifactLocation) => {
      const geojson = {
        type: 'Feature',
        geometry: {
          type: 'Point',
          coordinates: [125.6, 10.1],
        },
        properties: {
          name: 'Dinagat Islands',
        },
      };
      return Promise.resolve(JSON.stringify(geojson));
    });

    const div = global.document.createElement('div');
    global.document.body.appendChild(div);
    const props = { ...minimalProps, getArtifact: getArtifact };
    wrapper = mountWithIntl(<ShowArtifactMapView {...props} />, {
      attachTo: div,
    });

    setImmediate(() => {
      wrapper.update();
      expect(wrapper.find('#map')).toHaveLength(1);
      const center = wrapper.instance().leafletMap.getCenter();
      expect(center.lat).toBeCloseTo(10.1);
      expect(center.lng).toBeCloseTo(125.6);
      done();
    });
  });

  test('should fetch artifacts on component update', () => {
    instance = wrapper.instance();
    // @ts-expect-error -- TODO(FEINF-4162)
    jest.spyOn(instance, 'fetchArtifacts').mockImplementation();
    wrapper.setProps({ path: 'newpath', runUuid: 'newRunId' });
    expect(instance.fetchArtifacts).toHaveBeenCalled();
    expect(instance.props.getArtifact).toHaveBeenCalled();
  });
  test('clears a previous preview error when another artifact loads', async () => {
    const getArtifact = jest
      .fn<() => Promise<string>>()
      .mockRejectedValueOnce(new Error('too large'))
      .mockResolvedValueOnce(JSON.stringify({ type: 'FeatureCollection', features: [] }));
    wrapper = shallow(<ShowArtifactMapView {...minimalProps} getArtifact={getArtifact} />);
    await new Promise(setImmediate);
    expect(wrapper.instance().state.error).toBeDefined();
    wrapper.setProps({ path: 'valid.geojson' });
    await new Promise(setImmediate);
    expect(wrapper.instance().state.error).toBeUndefined();
    expect(wrapper.instance().state.loading).toBe(false);
    expect(wrapper.instance().state.features).toEqual({ type: 'FeatureCollection', features: [] });
  });

  test.each([
    ['Point', { type: 'Point', coordinates: [125.6, 10.1] }],
    [
      'Polygon',
      {
        type: 'Polygon',
        coordinates: [
          [
            [125, 10],
            [126, 10],
            [126, 11],
            [125, 10],
          ],
        ],
      },
    ],
  ])('applies only styling options from properties.style to a %s feature', async (_, geometry) => {
    const geojson = {
      type: 'Feature',
      geometry,
      properties: {
        style: { color: '#c00', radius: 8, attribution: '<b class="injected-attribution">x</b>', pane: 'popupPane' },
      },
    };
    const getArtifact = jest.fn(() => Promise.resolve(JSON.stringify(geojson)));
    wrapper = mountWithIntl(<ShowArtifactMapView {...minimalProps} getArtifact={getArtifact} />);
    await new Promise(setImmediate);
    wrapper.update();

    const container: HTMLElement = wrapper.instance().leafletMap.getContainer();
    const attributionControl = container.querySelector('.leaflet-control-attribution');
    expect(attributionControl).not.toBeNull();
    expect(attributionControl?.querySelector('.injected-attribution')).toBeNull();
    expect(container.querySelector('.leaflet-popup-pane path')).toBeNull();
    const paths = container.querySelectorAll('.leaflet-overlay-pane path');
    expect(paths).toHaveLength(1);
    expect(paths[0].getAttribute('stroke')).toBe('#c00');
    wrapper.unmount();
  });

  test('getFeatureStyle keeps only Leaflet styling options', () => {
    expect(
      getFeatureStyle({
        properties: {
          style: { color: 'red', weight: 2, radius: 5, fillOpacity: 0.5, attribution: '<b>x</b>', pane: 'p', other: 1 },
        },
      }),
    ).toEqual({ color: 'red', weight: 2, radius: 5, fillOpacity: 0.5 });
    expect(getFeatureStyle({ properties: {} })).toBeUndefined();
    expect(getFeatureStyle({ properties: { style: 'color: red' } })).toBeUndefined();
    expect(getFeatureStyle({})).toBeUndefined();
  });
});
