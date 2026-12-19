/**
 * NOTE: this code file was automatically migrated to TypeScript using ts-migrate and
 * may contain multiple `any` type annotations and `@ts-expect-error` directives.
 * If possible, please improve types while making changes to this file. If the type
 * annotations are already looking good, please remove this comment.
 */

import React, { Component } from 'react';
import { getArtifactContent } from '../../../common/utils/ArtifactUtils';
import './ShowArtifactMapView.css';
import 'leaflet/dist/leaflet.css';
import L from 'leaflet';
import icon from 'leaflet/dist/images/marker-icon.png';
import iconRetina from 'leaflet/dist/images/marker-icon-2x.png';
import iconShadow from 'leaflet/dist/images/marker-shadow.png';
import { ArtifactViewSkeleton } from './ArtifactViewSkeleton';
import { ArtifactViewErrorState } from './ArtifactViewErrorState';
import type { LoggedModelArtifactViewerProps } from './ArtifactViewComponents.types';
import { fetchArtifactUnified, type FetchArtifactUnifiedFn } from './utils/fetchArtifactUnified';
import sanitizeHtml from 'sanitize-html';

// Leaflet path styling options that a GeoJSON feature may set via `properties.style`.
// Other layer options (e.g. `attribution`, which Leaflet renders as HTML) are ignored.
const ALLOWED_STYLE_OPTIONS = [
  'stroke',
  'color',
  'weight',
  'opacity',
  'lineCap',
  'lineJoin',
  'dashArray',
  'dashOffset',
  'fill',
  'fillColor',
  'fillOpacity',
  'fillRule',
  'className',
  'interactive',
  'bubblingMouseEvents',
  'smoothFactor',
  'noClip',
  'radius',
];

export function getFeatureStyle(feature: any): Record<string, unknown> | undefined {
  const style = feature?.properties?.style;
  if (!style || typeof style !== 'object') {
    return undefined;
  }
  return Object.fromEntries(
    ALLOWED_STYLE_OPTIONS.filter((key) => Object.prototype.hasOwnProperty.call(style, key)).map((key) => [
      key,
      style[key],
    ]),
  );
}

function onEachFeature(feature: any, layer: any) {
  if (feature.properties && feature.properties.popupContent) {
    const { popupContent } = feature.properties;
    layer.bindPopup(sanitizeHtml(popupContent));
  }
}

type Props = {
  runUuid: string;
  path: string;
  getArtifact: FetchArtifactUnifiedFn;
} & LoggedModelArtifactViewerProps;

type State = any;

class ShowArtifactMapView extends Component<Props, State> {
  constructor(props: Props) {
    super(props);
    this.fetchArtifacts = this.fetchArtifacts.bind(this);
    this.leafletMap = undefined;
    this.mapDivId = 'map';
  }

  private artifactRequestId = 0;

  componentWillUnmount() {
    this.artifactRequestId += 1;
    this.leafletMap?.off();
    this.leafletMap?.remove();
  }

  static defaultProps = {
    getArtifact: fetchArtifactUnified,
  };

  leafletMap: any;
  mapDivId: any;
  mapRef: HTMLDivElement | null = null;

  state = {
    loading: true,
    error: undefined,
    features: undefined,
  };

  componentDidMount() {
    this.fetchArtifacts();
  }

  componentDidUpdate(prevProps: Props) {
    if (
      this.props.path !== prevProps.path ||
      this.props.runUuid !== prevProps.runUuid ||
      this.props.artifactRootUri !== prevProps.artifactRootUri ||
      this.props.isLoggedModelsMode !== prevProps.isLoggedModelsMode ||
      this.props.loggedModelId !== prevProps.loggedModelId
    ) {
      this.fetchArtifacts();
    }

    if (this.leafletMap !== undefined) {
      if (this.leafletMap.hasOwnProperty('_layers')) {
        this.leafletMap.off();
        this.leafletMap.remove();
        this.leafletMap = undefined;
      }
    }

    if (this.state.features !== undefined && this.mapRef) {
      const map = L.map(this.mapRef);

      // Load tiles from OSM with the corresponding attribution
      // Potentially, these could be set in an ENV VAR to use a custom map
      const tilesURL = 'https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png';
      const attr = '&copy; <a href="http://osm.org/copyright">OpenStreetMap</a> contributors';

      L.tileLayer(tilesURL, {
        attribution: attr,
      }).addTo(map);

      const geojsonLayer = L.geoJSON(this.state.features, {
        style: getFeatureStyle,
        pointToLayer(feature: any, latlng: any) {
          const style = getFeatureStyle(feature);
          if (style) {
            return L.circleMarker(latlng, style);
          } else if (feature.properties && feature.properties.icon) {
            return L.marker(latlng, {
              icon: L.icon(feature.properties && feature.properties.icon),
            });
          }
          return L.marker(latlng, {
            icon: L.icon({
              iconRetinaUrl: iconRetina,
              iconUrl: icon,
              shadowUrl: iconShadow,
              iconSize: [24, 36],
              iconAnchor: [12, 36],
            }),
          });
        },
        onEachFeature: onEachFeature,
      }).addTo(map);
      map.fitBounds(geojsonLayer.getBounds());
      this.leafletMap = map;
    }
  }

  render() {
    if (this.state.loading) {
      return <ArtifactViewSkeleton className="artifact-map-view-loading" />;
    }
    if (this.state.error) {
      return <ArtifactViewErrorState error={this.state.error} className="artifact-map-view-error" />;
    } else {
      return (
        <div className="map-container">
          <div
            id={this.mapDivId}
            ref={(ref) => {
              this.mapRef = ref;
            }}
          />
        </div>
      );
    }
  }

  /** Fetches artifacts and updates component state with the result */
  fetchArtifacts() {
    const requestId = ++this.artifactRequestId;
    const { artifactRootUri, path, runUuid, isLoggedModelsMode, loggedModelId } = this.props;
    this.setState({ loading: true, error: undefined, features: undefined });

    this.props
      .getArtifact?.({ artifactRootUri, path, runUuid, isLoggedModelsMode, loggedModelId }, getArtifactContent)
      .then((rawFeatures: any) => {
        if (requestId !== this.artifactRequestId) return;
        const parsedFeatures = JSON.parse(rawFeatures);
        this.setState({ features: parsedFeatures, error: undefined, loading: false });
      })
      .catch((error: any) => {
        if (requestId !== this.artifactRequestId) return;
        this.setState({ error: error, loading: false, features: undefined });
      });
  }
}

export default ShowArtifactMapView;
