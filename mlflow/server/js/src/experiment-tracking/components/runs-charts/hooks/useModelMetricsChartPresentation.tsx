import { createContext, useContext } from 'react';

const ModelMetricsChartPresentationContext = createContext(false);

export const ModelMetricsChartPresentationProvider = ModelMetricsChartPresentationContext.Provider;

export const useModelMetricsChartPresentation = () => useContext(ModelMetricsChartPresentationContext);
